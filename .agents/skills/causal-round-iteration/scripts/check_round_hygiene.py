#!/usr/bin/env python3
"""Authoritative round hygiene verifier for the adversarial causal inference lab.

Checks:
  1. Complete append-only retirement & active-registry contract in
     `scripts/swarm/run_sealed_eval.py` (`RETIRED_CONSUMED_SEALED_SUITES` superset
     of baseline, `ACTIVE_FRESH_SEALED_SUITES` present & empty, `ACTIVE_SUITE_SPECS`
     present & empty) plus anti-cheating firewall registries.
  2. Zero references to any retired/prohibited sealed suite across all of `oci/`,
     and zero `benchmarks` imports in active/new `oci/` modules (grandfathered
     historical `benchmarks.swarm_bench_v1.schema` imports are permitted ONLY in
     the 5 legacy V1/V2 files when their exact archival SHA-256 digests match).
  3. Zero AST-verified `np.empty` calls in active/new `oci/swarm_pipeline/`
     modules (zero false positives on docstrings/comments/string literals; legacy
     V1/V2 exemptions authenticated by exact archival SHA-256).
  4. Complete `UnifiedCausalPipelineV35` default configuration SHA-256 verification
     under the Safety-Floor + Blind-Dominance Ratchet: ALWAYS verifies archival
     `v35_base()` (`3cd5d3d6...`) and `round9_unified()` (`dfc0b8e1...`) preset
     digests AND verifies that `UnifiedCausalPipelineV35.__init__` matches the
     active promoted default (`round10_unified`, `c05f6421...`) cryptographically
     authenticated against `docs/swarm/round10/promotion_auth_r10.json` with zero
     unapproved future-round (`use_r11_*`+) flags leaking into defaults.
  5. Canonical freeze worktree & repo identity binding: matching HEAD and
     `HEAD:oci`, detached HEAD in `--freeze-mode`, `0`-byte `git status --porcelain
     --ignored` BEFORE and AFTER checks, and `--json-out` prohibited inside
     protected worktrees.
  6. Optional dual runner pin check (`--check-runner-pins`) verifying BOTH
     `run_rN_dev_sweep.py::FROZEN_CANDIDATE_FREEZE_COMMIT` and
     `run_rN_sealed_eval.py::FROZEN_ESTIMATOR_BASELINE_COMMIT` match the frozen
     estimator commit and its `oci` tree.
  7. Optional machine-verifiable authorization record validation (`--auth-record`).
  8. Repo AST anti-cheating audit (`audit_estimator_source(["oci/swarm_pipeline"])`),
     requiring Python 3.13+ and `0` violations in `--freeze-mode` or `--require-py313`.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import ast
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
from typing import Any, Mapping

_AUTHORIZATION_CONTINUITY_MODES: frozenset[str] = frozenset(
    {
        "pull_and_verify_sha256_before_stop",
        "single_host_durable_claim",
        "relocated_authenticated_claim",
    }
)
_AUTHORIZATION_HOST_RE = re.compile(r"\A[A-Za-z0-9](?:[A-Za-z0-9._-]{0,251}[A-Za-z0-9])?\Z", re.ASCII)
_CANONICAL_RFC3339_UTC_RE = re.compile(
    r"\A(?P<year>[0-9]{4})-(?P<month>[0-9]{2})-(?P<day>[0-9]{2})"
    r"T"
    r"(?P<hour>[0-9]{2}):(?P<minute>[0-9]{2}):(?P<second>[0-9]{2})"
    r"(?:\.(?P<frac>[0-9]{1,6}))?"
    r"(?P<tz>Z|\+00:00)\Z",
    re.ASCII,
)


def _strict_rfc8259_loads(raw_text: str, *, label: str = "JSON") -> Any:
    """Strict RFC-8259 JSON parser rejecting NaN/Infinity/-Infinity, float overflow (1e999), AND duplicate keys."""
    def _reject_const(tok: str) -> Any:
        raise ValueError(f"Non-standard JSON constant {tok!r} rejected in {label}")

    def _reject_nonfinite_float(tok: str) -> float:
        val = float(tok)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite JSON float literal {tok!r} rejected in {label}")
        return val

    def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON object key {k!r} rejected in {label}")
            out[k] = v
        return out

    return json.loads(
        raw_text,
        parse_constant=_reject_const,
        parse_float=_reject_nonfinite_float,
        object_pairs_hook=_reject_dup_keys,
    )


def _extract_terminal_json_verdict_body(rtext: str) -> tuple[str | None, str | None]:
    """Extract the exact unmodified JSON body of a terminal EOF ```json ... ``` block.

    ASTRA11-M1-P0-07: Locates fences using ONLY explicit LF (`\\n`) or CRLF (`\\r\\n`) boundaries —
    NEVER `splitlines()` or unicode `.strip()` — so illegal RFC-8259 control/line-separator chars
    (U+000B, U+000C, U+0085, U+2028, U+2029) are preserved verbatim and rejected by strict JSON parsing!
    """
    r_stripped = rtext.rstrip(" \t\r\n")
    if not r_stripped:
        return (
            None,
            "must terminate with a fenced ```json oci_audit_verdict_v1 block (no trailing non-whitespace text allowed)",
        )
    last_nl = r_stripped.rfind("\n")
    if last_nl < 0:
        return (
            None,
            "must terminate with a fenced ```json oci_audit_verdict_v1 block (no trailing non-whitespace text allowed)",
        )
    closing_line = r_stripped[last_nl + 1 :]
    if "\r" in closing_line or closing_line.strip(" \t") != "```":
        return (
            None,
            "must terminate with a fenced ```json oci_audit_verdict_v1 block (no trailing non-whitespace text allowed)",
        )
    body_end = last_nl - 1 if (last_nl > 0 and r_stripped[last_nl - 1] == "\r") else last_nl
    cursor = last_nl
    open_body_start: int | None = None
    while cursor > 0:
        prev_nl = r_stripped.rfind("\n", 0, cursor)
        line_raw = r_stripped[prev_nl + 1 : cursor]
        if line_raw.endswith("\r"):
            line_raw = line_raw[:-1]
        if "\r" not in line_raw:
            ls = line_raw.strip(" \t")
            if ls == "```json":
                open_body_start = cursor + 1
                break
            if ls.startswith("```"):
                break
        if prev_nl < 0:
            break
        cursor = prev_nl
    if open_body_start is None or open_body_start > body_end:
        return None, "missing terminal fenced ```json oci_audit_verdict_v1 block"
    return r_stripped[open_body_start:body_end], None


def _is_nonzero_hex40(val: Any) -> bool:
    return isinstance(val, str) and bool(_HEX40_RE.match(val)) and val != ("0" * 40)


def _is_nonzero_hex64(val: Any) -> bool:
    return isinstance(val, str) and bool(_HEX64_RE.match(val)) and val != ("0" * 64)

# Versioned append-only baseline of consumed sealed suites (R1..R10 + Power).
EXPECTED_RETIRED_CONSUMED_SEALED_SUITES: frozenset[str] = frozenset(
    {
        "adv_r1_sealed",
        "adv_r2_sealed",
        "adv_power_sealed",
        "adv_r3_sealed",
        "adv_r4_sealed",
        "adv_r5_sealed",
        "adv_r6_sealed",
        "adv_r7_sealed",
        "adv_r8_sealed",
        "adv_r9_sealed",
        "adv_r10_sealed",
    }
)

# Separate permanent prohibition for untouched firewalled prose sealed suite.
PERMANENTLY_PROHIBITED_UNTOUCHED_SUITES: frozenset[str] = frozenset({"adv_r9_prose_sealed"})

# Exact archival SHA-256 commitments for the 5 untouched legacy V1/V2 files in oci/swarm_pipeline/.
LEGACY_V1_V2_EXPECTED_SHA256S: dict[str, str] = {
    "engine_nonlinear.py": "a19e0b2bc91be8c38265e303494bef39bea9566a93a5bd1d7834ca5094b09870",
    "engine_semiparam.py": "40748d86a649f20321f1f09a0d78672a22dad09c5587804a56d115876096d097",
    "featurizer.py": "a714533bbca8cb51aec57ba8a0544aba3919e685ac7825ab3df293eb43894181",
    "unified.py": "3ecc0a050976e811ce5ac0d950a43509bc6f2269623447c7e72501c3334a36db",
    "unified_v2.py": "fea18271cd9035731ceedb8582f548042229661570ef4808209739a05ece7a87",
}

# Canonical V35_BASE, Round 9, and promoted Round 10 configuration digests (matches run_r10_dev_sweep.py).
FROZEN_V35_DEFAULT_CONFIG_SHA256: str = (
    "3cd5d3d612cca7615abc2cc5cc8b5c2f589833691ed5c7c7db4848716cc308d3"
)
FROZEN_R9_DEFAULT_CONFIG_SHA256: str = (
    "dfc0b8e177972fcb96d28ae2f053f4678e8bd351c220f505d5f424184db59dd3"
)
FROZEN_R10_DEFAULT_CONFIG_SHA256: str = (
    "c05f6421b1cbd33c1afc2e3f31b6e5714a36137a6d92690e4abceb13954497b8"
)
ACTIVE_PROMOTED_DEFAULT_PRESET: str = "round10_unified"
ACTIVE_PROMOTED_ROUND: int = 10
ACTIVE_PROMOTION_AUTH_RELPATH: Path = Path("docs/swarm/round10/promotion_auth_r10.json")

_BASELINE_RUNTIME_ONLY_KEYS: frozenset[str] = frozenset({"n_fold_jobs", "neural_device", "verbose"})

MANDATORY_R10_PARAMS: frozenset[str] = frozenset(
    {
        "use_r10_bin_logodds_cal",
        "use_r10_cate_family_eb",
        "use_r10_followup_wall",
        "use_r10_iv_gate_i3",
        "use_r10_logit_dina_cate",
        "use_r10_min_complement_mass",
        "use_r10_prop_null_cand",
        "use_r10_scale_aware_numkm",
        "use_r10_small_n_rmst",
        "use_r10_xmodal_bilin",
    }
)

# All 58 algorithmic constructor parameters required on UnifiedCausalPipelineV35.__init__.
MANDATORY_V35_PARAMS: frozenset[str] = frozenset(
    {
        "arms_ok_z",
        "cate_gate_bonferroni",
        "cf_trees",
        "encounter_mode",
        "encounter_rich_features",
        "exclude_cadence",
        "mil_encode_fn",
        "mil_inner_folds",
        "mil_integration_mode",
        "mil_max_chunks_per_patient",
        "mil_max_epochs_tier1",
        "mil_max_epochs_tier2",
        "mil_mode",
        "mil_model_path",
        "mil_replace_note_embedder",
        "mil_repr_dim",
        "mil_top_k_chunks",
        "mil_unfreeze_layers",
        "n_folds",
        "note_chunk_overlap",
        "note_chunk_pooling",
        "note_embedder",
        "note_max_chunks_per_note",
        "note_max_length",
        "note_patient_pooling",
        "note_pooling",
        "num_km_enable_anisotropy_centering",
        "num_km_max_clusters",
        "num_km_preserve_nominal_thresholds",
        "num_km_sim_threshold",
        "numeric_embedder",
        "oof_gate_level",
        "oof_select_z_margin",
        "rmst_n_bins",
        "use_arm_calibration",
        "use_centered_tensor",
        "use_copy_forward_dedup",
        "use_cross_modal_riesz",
        "use_feasibility_gates",
        "use_followup_support",
        "use_joint_support",
        "use_long_note_pos_pooling",
        "use_mkl_signed_interactions",
        "use_modality_presence",
        "use_neural_mil",
        "use_neural_numeric",
        "use_neural_text",
        "use_paraphrase_numkm",
        "use_phrase_adjustment",
        "use_phrase_balance",
        "use_phrase_transport",
        "use_r9_nonlinear_screen",
        "use_residual_midpoint",
        "use_sparse_effect",
        "use_sparse_prior",
        "use_sparse_propensity",
        "use_stratified_bounds",
        "use_wide_screen",
    }
)

_FUTURE_ROUND_FLAG_RE = re.compile(r"^use_r([1-9]\d+)_")
_HEX40_RE = re.compile(r"\A[0-9a-f]{40}\Z", re.ASCII)
_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z", re.ASCII)

_KNOWN_PY312_UNIFIED_V3_LINES: frozenset[str] = frozenset(
    {
        "mu0_oof[va], mu0_qf[k] = fk.mu0_va, fk.mu0_q",
        "mu1_oof[va], mu1_qf[k] = fk.mu1_va, fk.mu1_q",
    }
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _safe_read_and_parse(path: Path) -> tuple[str | None, ast.Module | None, str | None]:
    """Read UTF-8 text and parse AST cleanly without raising uncaught exceptions."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return None, None, f"{type(exc).__name__}: {exc}"
    try:
        tree = ast.parse(text, filename=str(path))
    except SyntaxError as exc:
        return text, None, f"SyntaxError at line {exc.lineno}: {exc.msg}"
    return text, tree, None


def _extract_top_level_literals(
    path: Path, target_names: tuple[str, ...]
) -> tuple[dict[str, Any], dict[str, str], str | None]:
    """Extract top-level literal assignments (sets/frozensets/dicts/tuples/lists/strings) via AST."""
    _, tree, parse_err = _safe_read_and_parse(path)
    if parse_err is not None or tree is None:
        return {}, {}, parse_err
    found: dict[str, Any] = {}
    malformed: dict[str, str] = {}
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
        if name not in target_names:
            continue
        if val_node is None:
            malformed[name] = "declaration has no assigned value"
            continue
        raw_node = val_node
        wrapper: str | None = None
        if (
            isinstance(val_node, ast.Call)
            and isinstance(val_node.func, ast.Name)
            and val_node.func.id in ("frozenset", "set", "tuple", "list", "dict")
        ):
            wrapper = val_node.func.id
            if not val_node.args and not val_node.keywords:
                found[name] = {} if wrapper == "dict" else []
                continue
            if len(val_node.args) == 1 and not val_node.keywords:
                raw_node = val_node.args[0]
            else:
                malformed[name] = f"unsupported {wrapper}(...) call form"
                continue
        try:
            literal = ast.literal_eval(raw_node)
        except Exception as exc:
            malformed[name] = f"non-literal value ({type(exc).__name__}: {exc})"
            continue
        if wrapper == "dict" and not isinstance(literal, dict):
            malformed[name] = "expected dict literal"
        elif wrapper in ("frozenset", "set", "tuple", "list") and not isinstance(
            literal, (set, frozenset, list, tuple)
        ):
            malformed[name] = f"expected collection inside {wrapper}()"
        else:
            found[name] = literal
    return found, malformed, None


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


def _git_info(path: Path) -> dict[str, Any]:
    """Inspect git HEAD, HEAD:oci, detached status, and spotless status."""
    if not path.is_dir():
        return {"ok": False, "error": f"Directory does not exist: {path}"}
    head_p = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    if head_p.returncode != 0:
        return {"ok": False, "error": f"git rev-parse HEAD failed: {head_p.stderr.strip()}"}
    head_sha = head_p.stdout.strip()
    oci_p = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD:oci"], capture_output=True, text=True, check=False
    )
    oci_tree = oci_p.stdout.strip() if oci_p.returncode == 0 else None
    sym_p = subprocess.run(
        ["git", "-C", str(path), "symbolic-ref", "--short", "-q", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    st_p = subprocess.run(
        ["git", "-C", str(path), "status", "--porcelain", "--ignored"],
        capture_output=True,
        text=True,
        check=False,
    )
    if st_p.returncode != 0:
        return {"ok": False, "error": f"git status failed: {st_p.stderr.strip()}"}
    dirty_bytes = len(st_p.stdout.encode("utf-8"))
    dirty_lines = [ln for ln in st_p.stdout.splitlines() if ln.strip()]
    return {
        "ok": True,
        "head_sha": head_sha,
        "oci_tree_sha1": oci_tree,
        "detached_head": sym_p.returncode != 0,
        "branch": None if sym_p.returncode != 0 else sym_p.stdout.strip(),
        "status_bytes": dirty_bytes,
        "dirty_entries_preview": dirty_lines[:20],
    }


def _path_is_inside(candidate: Path, parent: Path) -> bool:
    try:
        candidate.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _find_symbol_mutations_ast(
    tree: ast.Module, watched_names: frozenset[str]
) -> list[str]:
    """AUD-WF-P0-08: Detect re-declarations or post-declaration mutations of frozen registries."""
    violations: list[str] = []
    first_decl_nodes: dict[str, ast.AST] = {}
    decl_counts: dict[str, int] = {nm: 0 for nm in watched_names}

    for node in tree.body:
        name = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            name = node.targets[0].id
        if name in watched_names:
            decl_counts[name] += 1
            if name not in first_decl_nodes:
                first_decl_nodes[name] = node
            else:
                violations.append(
                    f"Duplicate top-level assignment to {name} at line {getattr(node, 'lineno', '?')}"
                )

    allowed_decl_ids = {id(n) for n in first_decl_nodes.values()}
    mutating_methods = frozenset(
        {
            "add",
            "update",
            "discard",
            "remove",
            "clear",
            "pop",
            "popitem",
            "setdefault",
            "append",
            "extend",
            "insert",
            "intersection_update",
            "difference_update",
            "symmetric_difference_update",
        }
    )

    def _walk_target(tgt: ast.AST, lineno: Any) -> None:
        if isinstance(tgt, ast.Name) and tgt.id in watched_names:
            violations.append(f"Post-declaration assignment/deletion of {tgt.id} at line {lineno}")
        elif isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name) and tgt.value.id in watched_names:
            violations.append(f"Subscript mutation of {tgt.value.id} at line {lineno}")
        elif isinstance(tgt, (ast.Tuple, ast.List)):
            for elt in tgt.elts:
                _walk_target(elt, lineno)

    for node in ast.walk(tree):
        if id(node) in allowed_decl_ids:
            continue
        lineno = getattr(node, "lineno", "?")
        if isinstance(node, ast.Assign):
            for t in node.targets:
                _walk_target(t, lineno)
        elif isinstance(node, ast.AnnAssign):
            _walk_target(node.target, lineno)
        elif isinstance(node, ast.AugAssign):
            _walk_target(node.target, lineno)
        elif isinstance(node, ast.Delete):
            for t in node.targets:
                _walk_target(t, lineno)
        elif isinstance(node, ast.Call):
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr in mutating_methods
                and isinstance(func.value, ast.Name)
                and func.value.id in watched_names
            ):
                violations.append(
                    f"Mutating method call {func.value.id}.{func.attr}() at line {lineno}"
                )
            elif isinstance(func, ast.Name) and func.id == "setattr" and len(node.args) >= 2:
                arg1 = node.args[1]
                if isinstance(arg1, ast.Constant) and isinstance(arg1.value, str) and arg1.value in watched_names:
                    violations.append(f"Dynamic setattr() targeting {arg1.value} at line {lineno}")
            elif (
                isinstance(func, ast.Attribute)
                and func.attr in ("update", "__setitem__", "pop", "setdefault")
                and isinstance(func.value, ast.Call)
                and isinstance(func.value.func, ast.Name)
                and func.value.func.id == "globals"
            ):
                violations.append(f"Dynamic globals().{func.attr}() mutation at line {lineno}")

    return violations


def _git_verify_commit_and_oci(
    repo: Path, commit_sha: str, expected_oci_tree: str | None
) -> tuple[bool, str | None, list[str]]:
    """Verify commit_sha resolves to a real Git commit object, is an ancestor of HEAD, and matches HEAD:oci."""
    errs: list[str] = []
    t_p = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "-t", commit_sha],
        capture_output=True,
        text=True,
        check=False,
    )
    if t_p.returncode != 0:
        return False, None, [f"Pinned SHA {commit_sha} not found in git: {t_p.stderr.strip()}"]
    obj_type = t_p.stdout.strip()
    if obj_type != "commit":
        return False, None, [f"Pinned SHA {commit_sha} is git object type {obj_type!r}, expected 'commit'"]

    anc_p = subprocess.run(
        ["git", "-C", str(repo), "merge-base", "--is-ancestor", commit_sha, "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if anc_p.returncode != 0:
        errs.append(f"Pinned commit {commit_sha} is not an ancestor of HEAD")

    p_oci = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", f"{commit_sha}:oci"],
        capture_output=True,
        text=True,
        check=False,
    )
    if p_oci.returncode != 0:
        errs.append(f"Pinned commit {commit_sha}:oci not resolvable: {p_oci.stderr.strip()}")
        return False, None, errs

    pin_oci_tree = p_oci.stdout.strip()
    if expected_oci_tree is not None and pin_oci_tree != expected_oci_tree:
        errs.append(f"Estimator tree drift: pinned {commit_sha}:oci ({pin_oci_tree}) != HEAD:oci ({expected_oci_tree})")
    return (not errs), pin_oci_tree, errs


def _parse_utc_iso(raw: Any, field_name: str) -> tuple[dt.datetime | None, str | None]:
    if not isinstance(raw, str) or not _CANONICAL_RFC3339_UTC_RE.match(raw):
        return None, f"Invalid canonical RFC-3339 UTC timestamp in {field_name}: {raw!r}"
    try:
        parsed = dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None, f"Invalid ISO-8601 timestamp in {field_name}: {raw!r}"
    if parsed.tzinfo is None:
        return None, f"{field_name} must include explicit UTC timezone: {raw!r}"
    return parsed.astimezone(dt.timezone.utc), None


def check_anti_cheating_and_retired(repo: Path) -> tuple[dict[str, Any], list[str]]:
    """AUD-WF-P0-08: Verify canonical run_sealed_eval.py has complete append-only retired set + empty active registries."""
    ac_path = _locate_anti_cheating(repo)
    sealed_runner_path = repo / "scripts/swarm/run_sealed_eval.py"
    errors: list[str] = []

    ac_vals: dict[str, Any] = {}
    if ac_path is None:
        errors.append(
            "Missing anti_cheating.py (checked benchmarks/swarm_bench_v1/anti_cheating.py and benchmarks/anti_cheating.py)"
        )
    else:
        ac_vals, ac_bad, ac_err = _extract_top_level_literals(
            ac_path, ("FORBIDDEN_IMPORT_SUBSTRINGS", "FORBIDDEN_IDENTIFIERS")
        )
        if ac_err:
            errors.append(f"Failed parsing {ac_path}: {ac_err}")
        for k, msg in ac_bad.items():
            errors.append(f"Malformed {k} in {ac_path}: {msg}")
        if not ac_vals.get("FORBIDDEN_IMPORT_SUBSTRINGS"):
            errors.append(f"FORBIDDEN_IMPORT_SUBSTRINGS missing or empty in {ac_path}")
        if not ac_vals.get("FORBIDDEN_IDENTIFIERS"):
            errors.append(f"FORBIDDEN_IDENTIFIERS missing or empty in {ac_path}")

    retired_list: list[str] = []
    active_fresh_list: list[str] | None = None
    active_specs_keys: list[str] | None = None

    if not sealed_runner_path.is_file():
        errors.append("Missing canonical retirement registry file: scripts/swarm/run_sealed_eval.py")
    else:
        r_vals, r_bad, r_err = _extract_top_level_literals(
            sealed_runner_path,
            ("RETIRED_CONSUMED_SEALED_SUITES", "ACTIVE_FRESH_SEALED_SUITES", "ACTIVE_SUITE_SPECS"),
        )
        if r_err:
            errors.append(f"Failed parsing scripts/swarm/run_sealed_eval.py: {r_err}")
        for k, msg in r_bad.items():
            errors.append(f"Malformed {k} in scripts/swarm/run_sealed_eval.py: {msg}")

        # 1. RETIRED_CONSUMED_SEALED_SUITES must exist, contain valid strings, and be >= expected append-only baseline.
        if "RETIRED_CONSUMED_SEALED_SUITES" not in r_vals:
            errors.append("Missing RETIRED_CONSUMED_SEALED_SUITES in scripts/swarm/run_sealed_eval.py")
        else:
            raw_ret = r_vals["RETIRED_CONSUMED_SEALED_SUITES"]
            if not isinstance(raw_ret, (set, frozenset, list, tuple)) or not all(
                isinstance(x, str) and x.strip() for x in raw_ret
            ):
                errors.append("RETIRED_CONSUMED_SEALED_SUITES must be a collection of non-empty strings")
            else:
                retired_set = set(raw_ret)
                retired_list = sorted(retired_set)
                missing_baseline = sorted(EXPECTED_RETIRED_CONSUMED_SEALED_SUITES - retired_set)
                if missing_baseline:
                    errors.append(
                        f"RETIRED_CONSUMED_SEALED_SUITES lost previously retired suite(s): {missing_baseline}"
                    )

        # 2. ACTIVE_FRESH_SEALED_SUITES MUST exist AND be empty.
        if "ACTIVE_FRESH_SEALED_SUITES" not in r_vals:
            errors.append("Missing ACTIVE_FRESH_SEALED_SUITES in scripts/swarm/run_sealed_eval.py")
        else:
            raw_af = r_vals["ACTIVE_FRESH_SEALED_SUITES"]
            if not isinstance(raw_af, (set, frozenset, list, tuple)):
                errors.append("ACTIVE_FRESH_SEALED_SUITES must be a set/frozenset/collection")
            else:
                active_fresh_list = sorted(str(x) for x in raw_af)
                if active_fresh_list:
                    errors.append(
                        f"ACTIVE_FRESH_SEALED_SUITES must be empty, found: {active_fresh_list}"
                    )

        # 3. ACTIVE_SUITE_SPECS MUST exist AND be an empty dict.
        if "ACTIVE_SUITE_SPECS" not in r_vals:
            errors.append("Missing ACTIVE_SUITE_SPECS in scripts/swarm/run_sealed_eval.py")
        else:
            raw_as = r_vals["ACTIVE_SUITE_SPECS"]
            if not isinstance(raw_as, dict):
                errors.append("ACTIVE_SUITE_SPECS must be a dict literal")
            else:
                active_specs_keys = sorted(str(k) for k in raw_as.keys())
                if active_specs_keys:
                    errors.append(
                        f"ACTIVE_SUITE_SPECS must be empty, found keys: {active_specs_keys}"
                    )

        # 4. Detect ANY post-declaration re-assignment or in-place mutation of the 3 registries!
        _, s_tree, s_err = _safe_read_and_parse(sealed_runner_path)
        if s_err is None and s_tree is not None:
            muts = _find_symbol_mutations_ast(
                s_tree,
                frozenset(
                    {
                        "RETIRED_CONSUMED_SEALED_SUITES",
                        "ACTIVE_FRESH_SEALED_SUITES",
                        "ACTIVE_SUITE_SPECS",
                    }
                ),
            )
            for m in muts:
                errors.append(f"Post-declaration registry mutation in run_sealed_eval.py: {m}")

    result = {
        "name": "anti_cheating_and_retired_registry",
        "status": "PASS" if not errors else "FAIL",
        "anti_cheating_path": str(ac_path.relative_to(repo)) if ac_path else None,
        "retired_registry_path": "scripts/swarm/run_sealed_eval.py" if sealed_runner_path.is_file() else None,
        "n_forbidden_imports": len(ac_vals.get("FORBIDDEN_IMPORT_SUBSTRINGS", []) or []),
        "n_forbidden_identifiers": len(ac_vals.get("FORBIDDEN_IDENTIFIERS", []) or []),
        "retired_sealed_count": len(retired_list),
        "retired_sealed_suites": retired_list,
        "permanently_prohibited_untouched_suites": sorted(PERMANENTLY_PROHIBITED_UNTOUCHED_SUITES),
        "active_fresh_sealed_suites": active_fresh_list,
        "active_suite_specs_keys": active_specs_keys,
        "errors": errors,
    }
    return result, retired_list


def check_legacy_file_hashes(repo: Path) -> tuple[dict[str, Any], set[str]]:
    """AUD-WF-P1-07: Authenticate exact archival SHA-256 digests of the 5 legacy V1/V2 files."""
    swarm_dir = repo / "oci/swarm_pipeline"
    verified_legacy: set[str] = set()
    mismatches: list[dict[str, Any]] = []
    missing: list[str] = []

    for fname, expected_sha in sorted(LEGACY_V1_V2_EXPECTED_SHA256S.items()):
        fpath = swarm_dir / fname
        if not fpath.is_file():
            missing.append(fname)
            continue
        try:
            actual_sha = _sha256_file(fpath)
        except OSError as exc:
            mismatches.append({"file": f"oci/swarm_pipeline/{fname}", "error": str(exc)})
            continue
        if actual_sha == expected_sha:
            verified_legacy.add(fname)
        else:
            mismatches.append(
                {
                    "file": f"oci/swarm_pipeline/{fname}",
                    "expected_sha256": expected_sha,
                    "actual_sha256": actual_sha,
                }
            )

    errors: list[str] = []
    if missing:
        errors.append(
            f"Missing {len(missing)}/{len(LEGACY_V1_V2_EXPECTED_SHA256S)} required frozen legacy V1/V2 file(s): "
            f"{sorted(missing)}"
        )
    if mismatches:
        errors.append(
            f"Modified frozen legacy V1/V2 file(s) ({[m['file'] for m in mismatches]}); "
            f"legacy exemptions revoked."
        )
    result = {
        "name": "legacy_v1_v2_hash_authentication",
        "status": "PASS" if not errors else "FAIL",
        "verified_count": len(verified_legacy),
        "expected_count": len(LEGACY_V1_V2_EXPECTED_SHA256S),
        "missing_legacy_files": sorted(missing),
        "modified_legacy_files": mismatches,
        "errors": errors,
    }
    return result, verified_legacy


def check_zero_retired_refs_in_oci(
    repo: Path,
    retired_suites: list[str],
    verified_legacy_files: set[str],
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

    watch_suites = sorted(
        set(retired_suites) | EXPECTED_RETIRED_CONSUMED_SEALED_SUITES | PERMANENTLY_PROHIBITED_UNTOUCHED_SUITES
    )
    suite_hits: list[dict[str, Any]] = []
    bench_imports: list[dict[str, Any]] = []
    legacy_schema_imports: list[dict[str, Any]] = []
    parse_errors: list[dict[str, Any]] = []

    for py_file in sorted(oci_dir.rglob("*.py")):
        rel = str(py_file.relative_to(repo))
        try:
            text = py_file.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            parse_errors.append({"file": rel, "error": f"{type(exc).__name__}: {exc}"})
            continue

        for line_no, line in enumerate(text.splitlines(), 1):
            for suite in watch_suites:
                if suite in line:
                    suite_hits.append({"file": rel, "line": line_no, "suite": suite})

        if "benchmarks" not in text:
            continue

        is_authenticated_legacy = (
            not strict_all_oci
            and py_file.parent == (repo / "oci/swarm_pipeline")
            and py_file.name in verified_legacy_files
        )
        try:
            tree = ast.parse(text, filename=rel)
        except SyntaxError as exc:
            parse_errors.append({"file": rel, "error": f"SyntaxError at line {exc.lineno}: {exc.msg}"})
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "benchmarks" or alias.name.startswith("benchmarks."):
                        entry = {"file": rel, "line": node.lineno, "module": alias.name}
                        if is_authenticated_legacy and alias.name == "benchmarks.swarm_bench_v1.schema":
                            legacy_schema_imports.append(entry)
                        else:
                            bench_imports.append(entry)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "benchmarks" or mod.startswith("benchmarks."):
                    entry = {"file": rel, "line": node.lineno, "module": mod}
                    if is_authenticated_legacy and mod == "benchmarks.swarm_bench_v1.schema":
                        legacy_schema_imports.append(entry)
                    else:
                        bench_imports.append(entry)

    errors = [f"{p['file']}: {p['error']}" for p in parse_errors]
    ok = not suite_hits and not bench_imports and not parse_errors
    return {
        "name": "zero_retired_refs_in_oci",
        "status": "PASS" if ok else "FAIL",
        "watched_suites_count": len(watch_suites),
        "retired_ref_hits": suite_hits,
        "benchmarks_imports": bench_imports,
        "authenticated_legacy_schema_imports": legacy_schema_imports,
        "parse_errors": parse_errors,
        "errors": errors,
    }


def _find_np_empty_calls_ast(tree: ast.Module) -> list[int]:
    """AUD-WF-P2-01: Genuine AST call inspection for np.empty / numpy.empty / aliased empty calls."""
    numpy_mod_aliases: set[str] = {"np", "numpy"}
    direct_empty_aliases: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "numpy":
                    numpy_mod_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module == "numpy":
            for alias in node.names:
                if alias.name == "empty":
                    direct_empty_aliases.add(alias.asname or alias.name)

    hit_lines: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "empty"
            and isinstance(func.value, ast.Name)
            and func.value.id in numpy_mod_aliases
        ):
            hit_lines.append(node.lineno)
        elif isinstance(func, ast.Name) and func.id in direct_empty_aliases:
            hit_lines.append(node.lineno)
    return sorted(hit_lines)


def check_zero_np_empty(
    repo: Path, verified_legacy_files: set[str], *, strict_all_oci: bool
) -> dict[str, Any]:
    scan_root = (repo / "oci") if strict_all_oci else (repo / "oci/swarm_pipeline")
    if not scan_root.is_dir():
        return {
            "name": "zero_np_empty_ast",
            "status": "FAIL",
            "scope": str(scan_root),
            "active_hits": [],
            "errors": [f"Directory not found: {scan_root}"],
        }

    active_hits: list[dict[str, Any]] = []
    legacy_counts: dict[str, int] = {}
    parse_errors: list[dict[str, Any]] = []
    scanned_active = 0

    for py_file in sorted(scan_root.rglob("*.py")):
        rel = str(py_file.relative_to(repo))
        is_authenticated_legacy = (
            not strict_all_oci
            and py_file.parent == (repo / "oci/swarm_pipeline")
            and py_file.name in verified_legacy_files
        )
        _, tree, err = _safe_read_and_parse(py_file)
        if err is not None or tree is None:
            parse_errors.append({"file": rel, "error": err or "AST parse failed"})
            continue

        lines = _find_np_empty_calls_ast(tree)
        if is_authenticated_legacy:
            if lines:
                legacy_counts[rel] = len(lines)
            continue

        scanned_active += 1
        for line_no in lines:
            active_hits.append({"file": rel, "line": line_no})

    errors = [f"{p['file']}: {p['error']}" for p in parse_errors]
    return {
        "name": "zero_np_empty_ast",
        "status": "PASS" if (not active_hits and not parse_errors) else "FAIL",
        "scope": "all_oci" if strict_all_oci else "active_oci_swarm_pipeline",
        "active_files_scanned": scanned_active,
        "active_hits_count": len(active_hits),
        "active_hits": active_hits[:50],
        "authenticated_legacy_v1_v2_counts": legacy_counts,
        "parse_errors": parse_errors,
        "errors": errors,
    }


def _extract_classmethod_defaults_dict(
    cls_node: ast.ClassDef, method_name: str
) -> tuple[dict[str, Any] | None, list[str]]:
    """Extract literal ``defaults = {...}`` dict from a UnifiedCausalPipelineV35 classmethod via AST."""
    fn_node: ast.FunctionDef | None = None
    for item in cls_node.body:
        if isinstance(item, ast.FunctionDef) and item.name == method_name:
            fn_node = item
            break
    if fn_node is None:
        return None, [f"UnifiedCausalPipelineV35.{method_name}() not found"]
    for stmt in fn_node.body:
        target_name = None
        val_node = None
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            target_name, val_node = stmt.target.id, stmt.value
        elif (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            target_name, val_node = stmt.targets[0].id, stmt.value
        if target_name == "defaults" and val_node is not None:
            try:
                lit = ast.literal_eval(val_node)
            except Exception as exc:
                return None, [f"Non-literal defaults dict in {method_name}(): {type(exc).__name__}: {exc}"]
            if not isinstance(lit, dict):
                return None, [f"{method_name}() defaults is not a dict literal"]
            return lit, []
    return None, [f"Literal defaults dict not found in UnifiedCausalPipelineV35.{method_name}()"]


def _normalize_and_hash_v35_config(
    raw_defaults: Mapping[str, Any],
    *,
    variant: str,
    max_allowed_round: int,
) -> tuple[dict[str, Any] | None, str | None, list[str]]:
    """Normalize UnifiedCausalPipelineV35 parameter mapping and compute canonical SHA-256."""
    errors: list[str] = []
    missing_mandatory = sorted(MANDATORY_V35_PARAMS - set(raw_defaults))
    if missing_mandatory:
        errors.append(
            f"Missing {len(missing_mandatory)} mandatory V35 constructor parameter(s) for {variant}: "
            f"{missing_mandatory[:10]}"
        )
        return None, None, errors

    eff: dict[str, Any] = {}
    for pname, pval in sorted(raw_defaults.items()):
        if pname in _BASELINE_RUNTIME_ONLY_KEYS:
            continue
        m_fut = _FUTURE_ROUND_FLAG_RE.match(pname)
        if m_fut:
            flag_round = int(m_fut.group(1))
            if flag_round > max_allowed_round:
                if pval is False:
                    continue  # Unapproved future-round opt-in flags defaulting to False preserve active digest.
                errors.append(
                    f"Unapproved future-round opt-in parameter {pname} (round {flag_round} > {max_allowed_round}) "
                    f"defaults to {pval!r} (expected False)"
                )
            elif pval is False:
                continue  # Matches run_r10_dev_sweep._compute_estimator_config_sha256: False use_r10_* omitted.
        eff[pname] = pval

    if eff.get("encounter_mode") is None:
        eff["encounter_mode"] = "off"
    if eff.get("use_mkl_signed_interactions") is None:
        eff["use_mkl_signed_interactions"] = bool(eff.get("use_centered_tensor", False))
    if eff.get("mil_replace_note_embedder") is None:
        eff["mil_replace_note_embedder"] = eff.get("mil_integration_mode") == "concat_legacy"
    if eff.get("oof_select_z_margin") is None:
        eff["oof_select_z_margin"] = 0.0

    raw_bytes = json.dumps(
        {"variant": str(variant), "params": eff},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    digest = hashlib.sha256(raw_bytes).hexdigest()
    return eff, digest, errors


def _compute_ast_v35_presets(
    uv3_path: Path, *, expected_default_preset: str
) -> tuple[dict[str, Any], list[str]]:
    """Extract UnifiedCausalPipelineV35.__init__ and named presets (v35_base, round9_unified, round10_unified) via AST."""
    _, tree, err = _safe_read_and_parse(uv3_path)
    if err is not None or tree is None:
        return {}, [f"Failed parsing {uv3_path}: {err}"]

    cls_node: ast.ClassDef | None = None
    init_fn: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "UnifiedCausalPipelineV35":
            cls_node = node
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    init_fn = item
                    break
            break

    if cls_node is None or init_fn is None:
        return {}, ["UnifiedCausalPipelineV35.__init__ not found"]

    init_raw: dict[str, Any] = {}
    errors: list[str] = []

    pos_args = init_fn.args.args
    pos_defs = init_fn.args.defaults
    offset = len(pos_args) - len(pos_defs)
    for arg, dnode in zip(pos_args[offset:], pos_defs):
        if arg.arg == "self":
            continue
        try:
            init_raw[arg.arg] = ast.literal_eval(dnode)
        except Exception:
            errors.append(f"Non-literal default on parameter {arg.arg}")

    for arg, dnode in zip(init_fn.args.kwonlyargs, init_fn.args.kw_defaults):
        if dnode is None:
            errors.append(f"Mandatory keyword-only parameter without default: {arg.arg}")
            continue
        try:
            init_raw[arg.arg] = ast.literal_eval(dnode)
        except Exception:
            errors.append(f"Non-literal default on kwonly parameter {arg.arg}")

    m_preset_rnd = re.fullmatch(r"round(\d+)_unified", expected_default_preset)
    max_init_round = int(m_preset_rnd.group(1)) if m_preset_rnd else 9

    init_eff, init_sha, init_errs = _normalize_and_hash_v35_config(
        init_raw, variant=expected_default_preset, max_allowed_round=max_init_round
    )
    errors.extend(init_errs)

    # Extract archival v35_base() preset (falling back to __init__ on older archival commits without v35_base()).
    v35_dict, v35_dict_errs = _extract_classmethod_defaults_dict(cls_node, "v35_base")
    has_v35_base_method = v35_dict is not None
    if has_v35_base_method and v35_dict is not None:
        v35_merged = dict(init_raw)
        v35_merged.update(v35_dict)
    else:
        v35_merged = dict(init_raw)
        if expected_default_preset != "v35_base":
            errors.extend(v35_dict_errs)
    v35_eff, v35_sha, v35_errs = _normalize_and_hash_v35_config(
        v35_merged, variant="v35_base", max_allowed_round=9
    )
    errors.extend(v35_errs)

    # Extract archival round9_unified() preset anchored atop v35_base defaults.
    r9_dict, r9_dict_errs = _extract_classmethod_defaults_dict(cls_node, "round9_unified")
    r9_sha: str | None = None
    if r9_dict is not None:
        r9_merged = dict(v35_merged)
        r9_merged.update(r9_dict)
        _, r9_sha, r9_errs = _normalize_and_hash_v35_config(
            r9_merged, variant="round9_unified", max_allowed_round=9
        )
        errors.extend(r9_errs)
    else:
        errors.extend(r9_dict_errs)

    # Extract round10_unified() preset anchored atop round9_unified defaults when present.
    r10_dict, r10_dict_errs = _extract_classmethod_defaults_dict(cls_node, "round10_unified")
    r10_sha: str | None = None
    if r10_dict is not None and r9_dict is not None:
        r10_merged = dict(v35_merged)
        r10_merged.update(r9_dict)
        r10_merged.update(r10_dict)
        _, r10_sha, r10_errs = _normalize_and_hash_v35_config(
            r10_merged, variant="round10_unified", max_allowed_round=10
        )
        errors.extend(r10_errs)
    elif expected_default_preset == "round10_unified":
        errors.extend(r10_dict_errs)

    # Optionally extract round11_unified() preset anchored atop round10_unified defaults when present.
    r11_dict, r11_dict_errs = _extract_classmethod_defaults_dict(cls_node, "round11_unified")
    r11_sha: str | None = None
    if r11_dict is not None and r10_dict is not None and r9_dict is not None:
        r11_merged = dict(v35_merged)
        r11_merged.update(r9_dict)
        r11_merged.update(r10_dict)
        r11_merged.update(r11_dict)
        _, r11_sha, r11_errs = _normalize_and_hash_v35_config(
            r11_merged, variant="round11_unified", max_allowed_round=11
        )
        errors.extend(r11_errs)
    elif expected_default_preset == "round11_unified":
        errors.extend(r11_dict_errs)

    return {
        "init_eff": init_eff,
        "init_sha": init_sha,
        "has_v35_base_method": has_v35_base_method,
        "v35_base_sha": v35_sha,
        "round9_unified_sha": r9_sha,
        "round10_unified_sha": r10_sha,
        "round11_unified_sha": r11_sha,
        "checked_param_count": len(init_eff) if init_eff is not None else 0,
        "v35_param_count": len(v35_eff) if v35_eff is not None else 0,
    }, errors


def _validate_unanimous_verdicts(
    verdicts: Any,
    *,
    field_label: str,
    repo: Path | None = None,
    verify_report_paths: bool = False,
    require_astra_cycles_cap: bool = False,
    round_num: int | None = None,
    expected_head: str | None = None,
    expected_frozen_commit: str | None = None,
    expected_oci_tree: str | None = None,
    require_canonical_report_evidence: bool = False,
) -> list[str]:
    errs: list[str] = []
    if not isinstance(verdicts, dict):
        return [f"Missing {field_label} object"]
    expected_roles = ("honesty", "auditor", "astra_bridge")
    extra_roles = sorted(set(verdicts.keys()) - set(expected_roles))
    if extra_roles:
        errs.append(f"Unexpected {field_label} role(s): {extra_roles}")
    seen_shas: dict[str, str] = {}
    canonical_report_patterns: dict[str, re.Pattern[str]] = {}
    if require_canonical_report_evidence and round_num is not None:
        rn = int(round_num)
        canonical_report_patterns = {
            "honesty": re.compile(rf"\Adocs/swarm/round{rn}/honesty_r{rn}\.md\Z", re.ASCII),
            "auditor": re.compile(
                rf"\Adocs/swarm/round{rn}/internal_audit_03_prefreeze(?:_c[1-9][0-9]*)?\.md\Z",
                re.ASCII,
            ),
            "astra_bridge": re.compile(
                rf"\Adocs/swarm/round{rn}/astra_audit_03[a-z]?_prefreeze(?:_c[1-9][0-9]*)?\.md\Z",
                re.ASCII,
            ),
        }
    for role, ok_statuses in (
        ("honesty", ("APPROVED",)),
        ("auditor", ("APPROVED",)),
        ("astra_bridge", ("PASS", "APPROVED")),
    ):
        v = verdicts.get(role)
        if not isinstance(v, dict):
            errs.append(f"Missing {field_label} verdict for {role}")
            continue
        if v.get("status") not in ok_statuses:
            errs.append(f"{field_label}.{role}.status is {v.get('status')!r}, expected {ok_statuses}")
        if role == "astra_bridge" and (require_astra_cycles_cap or "cycles_used" in v):
            cu_v = v.get("cycles_used")
            if type(cu_v) is not int or cu_v not in (1, 2):
                errs.append(
                    f"{field_label}.astra_bridge.cycles_used={cu_v!r} must be strict int in {{1, 2}}"
                )
        p0_v = v.get("open_p0")
        p1_v = v.get("open_p1")
        if type(p0_v) is not int or p0_v != 0 or type(p1_v) is not int or p1_v != 0:
            errs.append(
                f"{field_label}.{role} open_p0/open_p1 must be strict integer 0 "
                f"(got open_p0={p0_v!r}, open_p1={p1_v!r})"
            )
        rsha = v.get("report_sha256")
        if not _is_nonzero_hex64(rsha):
            errs.append(f"{field_label}.{role} missing valid non-zero 64-hex report_sha256")
        else:
            assert isinstance(rsha, str)
            if rsha in seen_shas:
                errs.append(
                    f"{field_label}.{role}.report_sha256 duplicates {field_label}.{seen_shas[rsha]}.report_sha256"
                )
            else:
                seen_shas[rsha] = role
            rp_raw = v.get("report_path")
            if require_canonical_report_evidence and rp_raw is None:
                errs.append(
                    f"{field_label}.{role}.report_path is mandatory for canonical M4 approval evidence"
                )
            elif rp_raw is not None:
                if not isinstance(rp_raw, str) or not rp_raw.strip():
                    errs.append(f"{field_label}.{role}.report_path is invalid: {rp_raw!r}")
                else:
                    rp_rel = Path(rp_raw)
                    if rp_rel.is_absolute() or ".." in rp_rel.parts:
                        errs.append(
                            f"{field_label}.{role}.report_path={rp_raw!r} must be a relative in-repo path"
                        )
                    elif (
                        role in canonical_report_patterns
                        and not canonical_report_patterns[role].match(rp_rel.as_posix())
                    ):
                        errs.append(
                            f"{field_label}.{role}.report_path={rp_raw!r} does not match canonical "
                            f"round {round_num} {role} approval report path"
                        )
                    elif verify_report_paths and repo is not None:
                        repo_res = repo.resolve()
                        rp_cand = repo_res / rp_rel
                        if rp_cand.is_symlink():
                            errs.append(
                                f"{field_label}.{role}.report_path={rp_raw!r} must not be a symlink"
                            )
                        else:
                            rp_full = rp_cand.resolve()
                            if not _path_is_inside(rp_full, repo_res):
                                errs.append(
                                    f"{field_label}.{role}.report_path={rp_raw!r} escapes repo root {repo_res}"
                                )
                            elif not rp_full.is_file() or _sha256_file(rp_full) != rsha:
                                errs.append(
                                    f"{field_label}.{role}.report_path={rp_raw!r} missing or SHA-256 mismatch vs report_sha256"
                                )
                            elif require_canonical_report_evidence and round_num is not None:
                                rn = int(round_num)
                                if rn >= 11:
                                    # ASTRA11-M1-P0-07: Unambiguous machine-readable terminal EOF
                                    # RFC-8259 JSON verdict block (`oci_audit_verdict_v1`) using
                                    # explicit LF/CRLF fence parsing & ZERO control-char normalization!
                                    try:
                                        rtext = rp_full.read_bytes().decode("utf-8")
                                    except UnicodeDecodeError as exc_u:
                                        errs.append(
                                            f"{field_label}.{role} report {rp_raw!r} invalid UTF-8 encoding: {exc_u}"
                                        )
                                        rtext = None
                                    if rtext is not None:
                                        raw_vjson, vblk_err = _extract_terminal_json_verdict_body(rtext)
                                        if vblk_err is not None or raw_vjson is None:
                                            errs.append(
                                                f"{field_label}.{role} report {rp_raw!r} {vblk_err}"
                                            )
                                        else:
                                            try:
                                                vblk = _strict_rfc8259_loads(
                                                    raw_vjson, label=f"{field_label}.{role} verdict block"
                                                )
                                            except Exception as exc_vb:
                                                errs.append(
                                                    f"{field_label}.{role} report {rp_raw!r} terminal JSON verdict block invalid: {exc_vb}"
                                                )
                                                vblk = None
                                            if vblk is not None:
                                                req_vkeys = {
                                                    "schema_version",
                                                    "round",
                                                    "milestone",
                                                    "role",
                                                    "verdict",
                                                    "open_p0",
                                                    "open_p1",
                                                    "execution_head",
                                                    "frozen_estimator_commit",
                                                    "oci_tree_sha1",
                                                }
                                                if role == "astra_bridge":
                                                    req_vkeys.add("cycles_used")
                                                allowed_vkeys = req_vkeys | {"verdict_utc"}
                                                if not isinstance(vblk, dict):
                                                    errs.append(
                                                        f"{field_label}.{role} report {rp_raw!r} terminal JSON verdict block must be an object"
                                                    )
                                                else:
                                                    miss_vk = sorted(req_vkeys - set(vblk.keys()))
                                                    extra_vk = sorted(set(vblk.keys()) - allowed_vkeys)
                                                    if miss_vk or extra_vk:
                                                        errs.append(
                                                            f"{field_label}.{role} report {rp_raw!r} verdict block keys invalid "
                                                            f"(missing={miss_vk}, extra={extra_vk})"
                                                        )
                                                    if vblk.get("schema_version") != "oci_audit_verdict_v1":
                                                        errs.append(
                                                            f"{field_label}.{role} report {rp_raw!r} verdict block schema_version="
                                                            f"{vblk.get('schema_version')!r} != 'oci_audit_verdict_v1'"
                                                        )
                                                    if type(vblk.get("round")) is not int or vblk.get("round") != rn:
                                                        errs.append(
                                                            f"{field_label}.{role} report {rp_raw!r} verdict block round="
                                                            f"{vblk.get('round')!r} != {rn}"
                                                        )
                                                    if vblk.get("milestone") not in ("M3_PREFREEZE", "M4_SEALED_EVAL"):
                                                        errs.append(
                                                            f"{field_label}.{role} report {rp_raw!r} verdict block milestone="
                                                            f"{vblk.get('milestone')!r} invalid"
                                                        )
                                                    if vblk.get("role") != role:
                                                        errs.append(
                                                            f"{field_label}.{role} report {rp_raw!r} verdict block role="
                                                            f"{vblk.get('role')!r} != {role!r}"
                                                        )
                                                    if (
                                                        vblk.get("verdict") not in ok_statuses
                                                        or vblk.get("verdict") != v.get("status")
                                                    ):
                                                        errs.append(
                                                            f"{field_label}.{role} report {rp_raw!r} verdict block verdict="
                                                            f"{vblk.get('verdict')!r} does not match expected {v.get('status')!r}"
                                                        )
                                                    if (
                                                        type(vblk.get("open_p0")) is not int
                                                        or vblk.get("open_p0") != 0
                                                        or type(vblk.get("open_p1")) is not int
                                                        or vblk.get("open_p1") != 0
                                                    ):
                                                        errs.append(
                                                            f"{field_label}.{role} report {rp_raw!r} verdict block open_p0/open_p1 must be strict 0"
                                                        )
                                                    if expected_head and vblk.get("execution_head") != expected_head:
                                                        errs.append(
                                                            f"{field_label}.{role} report {rp_raw!r} verdict block execution_head mismatch"
                                                        )
                                                    if (
                                                        expected_frozen_commit
                                                        and vblk.get("frozen_estimator_commit") != expected_frozen_commit
                                                    ):
                                                        errs.append(
                                                            f"{field_label}.{role} report {rp_raw!r} verdict block frozen_estimator_commit mismatch"
                                                        )
                                                    if expected_oci_tree and vblk.get("oci_tree_sha1") != expected_oci_tree:
                                                        errs.append(
                                                            f"{field_label}.{role} report {rp_raw!r} verdict block oci_tree_sha1 mismatch"
                                                        )
                                                    if role == "astra_bridge":
                                                        bcu = vblk.get("cycles_used")
                                                        if type(bcu) is not int or bcu not in (1, 2) or bcu != v.get("cycles_used"):
                                                            errs.append(
                                                                f"{field_label}.{role} report {rp_raw!r} verdict block cycles_used={bcu!r} mismatch"
                                                            )
                                                    if "verdict_utc" in vblk:
                                                        _, vu_err = _parse_utc_iso(
                                                            vblk.get("verdict_utc"),
                                                            f"{field_label}.{role}.verdict_block.verdict_utc",
                                                        )
                                                        if vu_err is not None:
                                                            errs.append(
                                                                f"{field_label}.{role} report {rp_raw!r} verdict block {vu_err}"
                                                            )
    return errs


def _validate_promotion_auth_record(
    repo: Path,
    promotion_auth_record: Path,
    *,
    expected_default_preset: str,
    actual_init_sha: str | None,
    v35_base_sha: str | None,
    round9_sha: str | None,
    retired_suites: list[str],
) -> tuple[bool, list[str]]:
    """Cryptographically verify oci_promotion_auth_v1 (strict_all_gates OR safety_floor_plus_blind_dominance_ratchet)."""
    errors: list[str] = []
    if not promotion_auth_record.is_file():
        return False, [f"Promotion authorization record not found: {promotion_auth_record}"]
    try:
        pdata = _strict_rfc8259_loads(
            promotion_auth_record.read_text(encoding="utf-8"),
            label=f"promotion_auth {promotion_auth_record}",
        )
    except Exception as exc:
        return False, [f"Failed reading promotion auth record: {type(exc).__name__}: {exc}"]
    if not isinstance(pdata, dict):
        return False, ["Promotion auth record must be a JSON object"]

    if pdata.get("schema_version") != "oci_promotion_auth_v1":
        errors.append(
            f"promotion_auth schema_version={pdata.get('schema_version')!r} (expected 'oci_promotion_auth_v1')"
        )
    rnd = pdata.get("round")
    if type(rnd) is not int or rnd < 1:
        errors.append(f"promotion_auth invalid/missing integer round={rnd!r}")

    promo_rule = str(pdata.get("promotion_rule") or "strict_all_gates")
    if promo_rule not in ("strict_all_gates", "safety_floor_plus_blind_dominance_ratchet"):
        errors.append(f"promotion_auth unsupported promotion_rule={promo_rule!r}")

    preset_name = pdata.get("approved_default_preset")
    if preset_name is not None and preset_name != expected_default_preset:
        errors.append(
            f"promotion_auth approved_default_preset ({preset_name!r}) != expected ({expected_default_preset!r})"
        )

    cfg_sha = pdata.get("approved_default_config_sha256")
    if not isinstance(cfg_sha, str) or not _HEX64_RE.match(cfg_sha):
        errors.append("promotion_auth invalid/missing 64-hex approved_default_config_sha256")
    elif actual_init_sha is None or cfg_sha != actual_init_sha:
        errors.append(
            f"promotion_auth approved_default_config_sha256 ({cfg_sha}) != "
            f"live UnifiedCausalPipelineV35 config digest ({actual_init_sha})"
        )

    if pdata.get("explicit_user_promotion_approved") is not True:
        errors.append("promotion_auth requires explicit_user_promotion_approved == True")
    ref_str = pdata.get("user_approval_ref")
    if not isinstance(ref_str, str) or not ref_str.strip():
        errors.append("promotion_auth missing non-empty user_approval_ref")
    _, ts_err = _parse_utc_iso(pdata.get("approved_utc"), "promotion_auth.approved_utc")
    if ts_err:
        errors.append(ts_err)

    ret_suite = pdata.get("retired_sealed_suite")
    if not isinstance(ret_suite, str) or not ret_suite.strip():
        errors.append("promotion_auth missing retired_sealed_suite")
    elif ret_suite not in set(retired_suites):
        errors.append(
            f"promotion_auth retired_sealed_suite {ret_suite!r} is NOT retired in RETIRED_CONSUMED_SEALED_SUITES"
        )

    # Verify preserved archival preset commitments when declared (mandatory under ratchet rule).
    arch_presets = pdata.get("preserved_archival_presets")
    if promo_rule == "safety_floor_plus_blind_dominance_ratchet" or arch_presets is not None:
        if not isinstance(arch_presets, dict):
            errors.append("promotion_auth missing preserved_archival_presets mapping")
        else:
            if arch_presets.get("v35_base") != FROZEN_V35_DEFAULT_CONFIG_SHA256:
                errors.append("promotion_auth preserved_archival_presets.v35_base digest mismatch")
            elif v35_base_sha != FROZEN_V35_DEFAULT_CONFIG_SHA256:
                errors.append(f"live v35_base() digest ({v35_base_sha}) != {FROZEN_V35_DEFAULT_CONFIG_SHA256}")
            if arch_presets.get("round9_unified") != FROZEN_R9_DEFAULT_CONFIG_SHA256:
                errors.append("promotion_auth preserved_archival_presets.round9_unified digest mismatch")
            elif round9_sha != FROZEN_R9_DEFAULT_CONFIG_SHA256:
                errors.append(f"live round9_unified() digest ({round9_sha}) != {FROZEN_R9_DEFAULT_CONFIG_SHA256}")

    if promo_rule == "safety_floor_plus_blind_dominance_ratchet":
        # Non-circular git ancestry & frozen oci tree authentication across blind/estimator/retirement/closeout commits.
        frozen_oci = pdata.get("frozen_oci_tree_sha1")
        if not isinstance(frozen_oci, str) or not _HEX40_RE.match(frozen_oci):
            errors.append("promotion_auth invalid/missing 40-hex frozen_oci_tree_sha1")
            frozen_oci = None
        for ck, check_oci in (
            ("blind_execution_commit", True),
            ("frozen_estimator_commit", True),
            ("permanent_retirement_commit", True),
            ("archival_closeout_commit", False),
        ):
            cv = pdata.get(ck)
            if not isinstance(cv, str) or not _HEX40_RE.match(cv):
                errors.append(f"promotion_auth invalid/missing 40-hex {ck!r}")
            else:
                _, _, c_errs = _git_verify_commit_and_oci(repo, cv, frozen_oci if check_oci else None)
                errors.extend(f"promotion_auth.{ck}: {e}" for e in c_errs)

        sf = pdata.get("safety_floors")
        if not isinstance(sf, dict):
            errors.append("promotion_auth missing safety_floors object")
        else:
            for bkey in (
                "authoritative_sealed_verified",
                "gate6_invariances_passed",
                "companion_attestations_passed",
                "permanent_retirement_committed",
                "zero_open_leakage_or_cheating_p0",
                "zero_catastrophic_false_abstention_or_contract_regressions",
                "final_audit_04_closed",
            ):
                if sf.get(bkey) is not True:
                    errors.append(f"promotion_auth safety_floors.{bkey} must be True")
        if pdata.get("blind_dominance_verified") is not True:
            errors.append("promotion_auth requires blind_dominance_verified == True")

        # Verify transparent strict_d8_verdict scorecard digest on disk when present.
        sd8 = pdata.get("strict_d8_verdict")
        if not isinstance(sd8, dict) or not _HEX64_RE.match(str(sd8.get("scorecard_sha256") or "")):
            errors.append("promotion_auth missing strict_d8_verdict with 64-hex scorecard_sha256")
        else:
            sc_rel = sd8.get("scorecard_path")
            if isinstance(sc_rel, str) and (repo / sc_rel).is_file():
                actual_sc = _sha256_file(repo / sc_rel)
                if actual_sc != sd8["scorecard_sha256"]:
                    errors.append(
                        f"promotion_auth strict_d8_verdict scorecard SHA-256 mismatch on {sc_rel}: "
                        f"disk={actual_sc} auth={sd8['scorecard_sha256']}"
                    )

        # Verify all 3 Final Audit #4 verdicts have open_p0 == 0 and exact on-disk report SHA-256s.
        verdicts = pdata.get("final_audit_verdicts")
        if not isinstance(verdicts, dict):
            errors.append("promotion_auth missing final_audit_verdicts object")
        else:
            for role, ok_statuses in (
                ("honesty", ("APPROVED",)),
                ("auditor", ("APPROVED",)),
                ("astra_bridge", ("PASS", "APPROVED", "ACCEPT_ARCHIVAL_CLOSURE_WITH_QUALIFICATIONS")),
            ):
                v = verdicts.get(role)
                if not isinstance(v, dict):
                    errors.append(f"promotion_auth missing final_audit_verdicts.{role}")
                    continue
                if v.get("status") not in ok_statuses:
                    errors.append(
                        f"promotion_auth final_audit_verdicts.{role}.status={v.get('status')!r}, expected {ok_statuses}"
                    )
                if v.get("open_p0", 1) != 0:
                    errors.append(f"promotion_auth final_audit_verdicts.{role} has nonzero open_p0")
                rsha = v.get("report_sha256")
                if not isinstance(rsha, str) or not _HEX64_RE.match(rsha):
                    errors.append(f"promotion_auth final_audit_verdicts.{role} missing 64-hex report_sha256")
                    continue
                rpath = v.get("report_path")
                if not isinstance(rpath, str) or not rpath.strip():
                    errors.append(f"promotion_auth final_audit_verdicts.{role} missing report_path")
                elif not (repo / rpath).is_file():
                    errors.append(f"promotion_auth final_audit_verdicts.{role} file not found: {rpath}")
                else:
                    disk_sha = _sha256_file(repo / rpath)
                    if disk_sha != rsha:
                        errors.append(
                            f"promotion_auth final_audit_verdicts.{role} SHA-256 mismatch on {rpath}: "
                            f"disk={disk_sha} auth={rsha}"
                        )
    else:
        ginfo = _git_info(repo)
        for hk in ("execution_head", "oci_tree_sha1"):
            hv = pdata.get(hk)
            if not isinstance(hv, str) or not _HEX40_RE.match(hv):
                errors.append(f"promotion_auth invalid/missing 40-hex {hk!r}")
        if ginfo.get("ok"):
            if pdata.get("execution_head") != ginfo["head_sha"]:
                errors.append(
                    f"promotion_auth execution_head ({pdata.get('execution_head')}) != HEAD ({ginfo['head_sha']})"
                )
            if pdata.get("oci_tree_sha1") != ginfo["oci_tree_sha1"]:
                errors.append(
                    f"promotion_auth oci_tree_sha1 ({pdata.get('oci_tree_sha1')}) != HEAD:oci ({ginfo['oci_tree_sha1']})"
                )
        else:
            errors.append(f"promotion_auth cannot bind git identity: {ginfo.get('error')}")
        for bkey in ("promotion_eligible", "authoritative_sealed_verified"):
            if pdata.get(bkey) is not True:
                errors.append(f"promotion_auth requires {bkey} == True")
        errors.extend(_validate_unanimous_verdicts(pdata.get("final_audit_verdicts"), field_label="final_audit_verdicts"))

    return (not errors), errors


def check_default_preset(
    repo: Path,
    *,
    expected_default_preset: str,
    allow_promoted: bool,
    freeze_mode: bool,
    promotion_auth_record: Path | None,
    retired_suites: list[str],
) -> dict[str, Any]:
    """Authenticate active production default preset (promoted round10_unified or V35_BASE) AND archival presets."""
    uv3_path = _locate_unified_v3(repo)
    if uv3_path is None:
        return {
            "name": "default_preset_and_archival_digests",
            "status": "FAIL",
            "errors": [
                "Missing unified_v3.py (checked oci/swarm_pipeline/unified_v3.py and oci/models/unified_v3.py)"
            ],
        }

    eff_preset = expected_default_preset
    presets, errors = _compute_ast_v35_presets(uv3_path, expected_default_preset=eff_preset)
    actual_init_sha = presets.get("init_sha")
    v35_base_sha = presets.get("v35_base_sha")
    round9_sha = presets.get("round9_unified_sha")
    round10_sha = presets.get("round10_unified_sha")

    # ALWAYS enforce exact archival v35_base() and round9_unified() digests!
    v35_digest_match = v35_base_sha == FROZEN_V35_DEFAULT_CONFIG_SHA256
    r9_digest_match = round9_sha == FROZEN_R9_DEFAULT_CONFIG_SHA256
    if v35_base_sha is not None and not v35_digest_match:
        errors.append(
            f"Archival v35_base() config SHA-256 mismatch: "
            f"actual={v35_base_sha} expected={FROZEN_V35_DEFAULT_CONFIG_SHA256}"
        )
    if round9_sha is not None and not r9_digest_match:
        errors.append(
            f"Archival round9_unified() config SHA-256 mismatch: "
            f"actual={round9_sha} expected={FROZEN_R9_DEFAULT_CONFIG_SHA256}"
        )

    promo_auth_ok = False
    auth_path_used: Path | None = promotion_auth_record
    if eff_preset == "v35_base":
        expected_init_sha = FROZEN_V35_DEFAULT_CONFIG_SHA256
        if not allow_promoted and actual_init_sha is not None and actual_init_sha != expected_init_sha:
            errors.append(
                f"V35_BASE effective default config SHA-256 mismatch: "
                f"actual={actual_init_sha} expected={expected_init_sha}"
            )
    else:
        expected_init_sha = (
            FROZEN_R10_DEFAULT_CONFIG_SHA256 if eff_preset == "round10_unified" else None
        )
        if eff_preset == "round10_unified":
            if actual_init_sha is not None and actual_init_sha != FROZEN_R10_DEFAULT_CONFIG_SHA256:
                errors.append(
                    f"Promoted round10_unified default config SHA-256 mismatch: "
                    f"actual={actual_init_sha} expected={FROZEN_R10_DEFAULT_CONFIG_SHA256}"
                )
            if round10_sha is not None and round10_sha != FROZEN_R10_DEFAULT_CONFIG_SHA256:
                errors.append(
                    f"round10_unified() classmethod config SHA-256 mismatch: "
                    f"actual={round10_sha} expected={FROZEN_R10_DEFAULT_CONFIG_SHA256}"
                )
            if auth_path_used is None:
                cand_auth = repo / ACTIVE_PROMOTION_AUTH_RELPATH
                if cand_auth.is_file():
                    auth_path_used = cand_auth
        if auth_path_used is not None:
            ok_p, p_errs = _validate_promotion_auth_record(
                repo,
                auth_path_used,
                expected_default_preset=eff_preset,
                actual_init_sha=actual_init_sha,
                v35_base_sha=v35_base_sha,
                round9_sha=round9_sha,
                retired_suites=retired_suites,
            )
            promo_auth_ok = ok_p
            errors.extend(p_errs)
        elif freeze_mode or not allow_promoted:
            errors.append(
                f"Promoted default preset {eff_preset!r} requires a verified promotion auth record "
                f"(expected {ACTIVE_PROMOTION_AUTH_RELPATH} or --promotion-auth-record)"
            )

    init_digest_match = (
        actual_init_sha == expected_init_sha if expected_init_sha is not None else promo_auth_ok
    )

    return {
        "name": "default_preset_and_archival_digests",
        "status": "PASS" if not errors else "FAIL",
        "file": str(uv3_path.relative_to(repo)),
        "expected_default_preset": eff_preset,
        "allow_promoted": allow_promoted,
        "promotion_auth_verified": promo_auth_ok,
        "promotion_auth_path": str(auth_path_used) if auth_path_used is not None else None,
        "checked_param_count": presets.get("checked_param_count", 0),
        "actual_config_sha256": actual_init_sha,
        "expected_default_sha256": expected_init_sha,
        "default_digest_match": init_digest_match,
        "v35_base_config_sha256": v35_base_sha,
        "expected_v35_base_sha256": FROZEN_V35_DEFAULT_CONFIG_SHA256,
        "v35_base_digest_match": v35_digest_match,
        "round9_unified_config_sha256": round9_sha,
        "expected_round9_sha256": FROZEN_R9_DEFAULT_CONFIG_SHA256,
        "round9_digest_match": r9_digest_match,
        "round10_unified_config_sha256": round10_sha,
        "round11_unified_config_sha256": presets.get("round11_unified_sha"),
        "errors": errors,
    }


def check_freeze_identity_and_cleanliness(
    repo: Path,
    freeze_path: Path | None,
    *,
    freeze_mode: bool,
    expected_commit: str | None,
    expected_oci_tree: str | None,
    json_out: Path | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """AUD-WF-P1-06: Bind --repo & --freeze-worktree to one canonical commit/oci tree & spotless state."""
    if freeze_path is None and not freeze_mode:
        return (
            {
                "name": "freeze_identity_and_cleanliness",
                "status": "SKIPPED",
                "reason": "neither --freeze-worktree nor --freeze-mode supplied",
            },
            {},
        )

    target_freeze = freeze_path if freeze_path is not None else repo
    errors: list[str] = []

    if json_out is not None:
        if _path_is_inside(json_out, repo) or _path_is_inside(json_out, target_freeze):
            errors.append(
                f"--json-out ({json_out}) MUST reside outside protected repo/freeze worktrees"
            )

    repo_git = _git_info(repo)
    freeze_git = repo_git if target_freeze.resolve() == repo.resolve() else _git_info(target_freeze)

    if not repo_git.get("ok"):
        errors.append(f"Repo git inspection failed: {repo_git.get('error')}")
    if not freeze_git.get("ok"):
        errors.append(f"Freeze worktree git inspection failed: {freeze_git.get('error')}")

    if repo_git.get("ok") and freeze_git.get("ok"):
        if repo_git["head_sha"] != freeze_git["head_sha"]:
            errors.append(
                f"HEAD mismatch between --repo ({repo_git['head_sha']}) and "
                f"--freeze-worktree ({freeze_git['head_sha']})"
            )
        if repo_git["oci_tree_sha1"] != freeze_git["oci_tree_sha1"]:
            errors.append(
                f"HEAD:oci tree mismatch between --repo ({repo_git['oci_tree_sha1']}) and "
                f"--freeze-worktree ({freeze_git['oci_tree_sha1']})"
            )
        if repo_git["status_bytes"] != 0:
            errors.append(
                f"--repo is dirty ({repo_git['status_bytes']} bytes): {repo_git['dirty_entries_preview'][:5]}"
            )
        if freeze_git["status_bytes"] != 0:
            errors.append(
                f"--freeze-worktree is dirty ({freeze_git['status_bytes']} bytes): "
                f"{freeze_git['dirty_entries_preview'][:5]}"
            )
        if freeze_mode:
            if not repo_git["detached_head"]:
                errors.append(
                    f"--freeze-mode requires detached HEAD on --repo, but it is attached to branch {repo_git['branch']!r}"
                )
            if not freeze_git["detached_head"]:
                errors.append(
                    f"--freeze-mode requires detached HEAD on --freeze-worktree, but it is attached to branch {freeze_git['branch']!r}"
                )
            if expected_commit is None:
                errors.append("--freeze-mode requires explicit --expected-commit <40-hex>")
            if expected_oci_tree is None:
                errors.append("--freeze-mode requires explicit --expected-oci-tree <40-hex>")
        if expected_commit is not None:
            if not _HEX40_RE.match(expected_commit):
                errors.append(f"--expected-commit is not valid 40-hex: {expected_commit!r}")
            elif freeze_git["head_sha"] != expected_commit:
                errors.append(
                    f"HEAD {freeze_git['head_sha']} != --expected-commit {expected_commit}"
                )
        if expected_oci_tree is not None:
            if not _HEX40_RE.match(expected_oci_tree):
                errors.append(f"--expected-oci-tree is not valid 40-hex: {expected_oci_tree!r}")
            elif freeze_git["oci_tree_sha1"] != expected_oci_tree:
                errors.append(
                    f"HEAD:oci {freeze_git['oci_tree_sha1']} != --expected-oci-tree {expected_oci_tree}"
                )

    result = {
        "name": "freeze_identity_and_cleanliness",
        "status": "PASS" if not errors else "FAIL",
        "freeze_mode": freeze_mode,
        "repo": str(repo),
        "freeze_worktree": str(target_freeze),
        "head_sha": freeze_git.get("head_sha"),
        "oci_tree_sha1": freeze_git.get("oci_tree_sha1"),
        "repo_detached_head": repo_git.get("detached_head"),
        "detached_head": freeze_git.get("detached_head"),
        "repo_status_bytes_pre": repo_git.get("status_bytes"),
        "freeze_status_bytes_pre": freeze_git.get("status_bytes"),
        "errors": errors,
    }
    return result, freeze_git


def check_runner_freeze_pins(
    repo: Path,
    *,
    enabled: bool,
    round_num: int,
    expected_frozen_estimator_commit: str | None,
) -> dict[str, Any]:
    """AUD-WF-P0-02: Verify BOTH dev adjudicator & sealed runner pin identical valid frozen estimator commit."""
    if not enabled:
        return {
            "name": "dual_runner_freeze_pins",
            "status": "SKIPPED",
            "reason": "--check-runner-pins not supplied",
        }

    dev_runner = repo / f"scripts/swarm/run_r{round_num}_dev_sweep.py"
    sealed_runner = repo / f"scripts/swarm/run_r{round_num}_sealed_eval.py"
    errors: list[str] = []

    dev_pin: str | None = None
    sealed_pin: str | None = None
    expected_baseline_digests = {
        "FROZEN_V35_DEFAULT_CONFIG_SHA256": FROZEN_V35_DEFAULT_CONFIG_SHA256,
        "FROZEN_R9_DEFAULT_CONFIG_SHA256": FROZEN_R9_DEFAULT_CONFIG_SHA256,
        "FROZEN_R10_DEFAULT_CONFIG_SHA256": FROZEN_R10_DEFAULT_CONFIG_SHA256,
    }
    baseline_digests_checked = 0
    baseline_digests_ok = True

    if not dev_runner.is_file():
        errors.append(f"Missing dev runner: {dev_runner.relative_to(repo)}")
    else:
        target_dev_names = ("FROZEN_CANDIDATE_FREEZE_COMMIT",) + (
            tuple(expected_baseline_digests.keys()) if round_num >= 11 else ()
        )
        vals, bad, err = _extract_top_level_literals(dev_runner, target_dev_names)
        if err:
            errors.append(f"Parse error in {dev_runner.name}: {err}")
        elif "FROZEN_CANDIDATE_FREEZE_COMMIT" in bad:
            errors.append(f"Malformed FROZEN_CANDIDATE_FREEZE_COMMIT: {bad['FROZEN_CANDIDATE_FREEZE_COMMIT']}")
        elif not isinstance(vals.get("FROZEN_CANDIDATE_FREEZE_COMMIT"), str):
            errors.append(f"Missing FROZEN_CANDIDATE_FREEZE_COMMIT in {dev_runner.name}")
        else:
            dev_pin = vals["FROZEN_CANDIDATE_FREEZE_COMMIT"]
        if round_num >= 11:
            for dname, dexp in expected_baseline_digests.items():
                if dname in bad:
                    errors.append(f"Malformed {dname} in {dev_runner.name}: {bad[dname]}")
                    baseline_digests_ok = False
                elif dname in vals:
                    baseline_digests_checked += 1
                    if vals[dname] != dexp:
                        errors.append(
                            f"Baseline digest mismatch in {dev_runner.name}::{dname}: "
                            f"got={vals[dname]!r}, expected={dexp!r}"
                        )
                        baseline_digests_ok = False

    if not sealed_runner.is_file():
        errors.append(f"Missing sealed runner: {sealed_runner.relative_to(repo)}")
    else:
        target_sealed_names = ("FROZEN_ESTIMATOR_BASELINE_COMMIT",) + (
            tuple(expected_baseline_digests.keys()) if round_num >= 11 else ()
        )
        vals, bad, err = _extract_top_level_literals(sealed_runner, target_sealed_names)
        if err:
            errors.append(f"Parse error in {sealed_runner.name}: {err}")
        elif "FROZEN_ESTIMATOR_BASELINE_COMMIT" in bad:
            errors.append(f"Malformed FROZEN_ESTIMATOR_BASELINE_COMMIT: {bad['FROZEN_ESTIMATOR_BASELINE_COMMIT']}")
        elif not isinstance(vals.get("FROZEN_ESTIMATOR_BASELINE_COMMIT"), str):
            errors.append(f"Missing FROZEN_ESTIMATOR_BASELINE_COMMIT in {sealed_runner.name}")
        else:
            sealed_pin = vals["FROZEN_ESTIMATOR_BASELINE_COMMIT"]
        if round_num >= 11:
            for dname, dexp in expected_baseline_digests.items():
                if dname in bad:
                    errors.append(f"Malformed {dname} in {sealed_runner.name}: {bad[dname]}")
                    baseline_digests_ok = False
                elif dname in vals:
                    baseline_digests_checked += 1
                    if vals[dname] != dexp:
                        errors.append(
                            f"Baseline digest mismatch in {sealed_runner.name}::{dname}: "
                            f"got={vals[dname]!r}, expected={dexp!r}"
                        )
                        baseline_digests_ok = False

    if dev_pin is not None and not _HEX40_RE.match(dev_pin):
        errors.append(
            f"Dev adjudicator FROZEN_CANDIDATE_FREEZE_COMMIT is not a pinned 40-hex commit: {dev_pin!r}"
        )
    if sealed_pin is not None and not _HEX40_RE.match(sealed_pin):
        errors.append(
            f"Sealed runner FROZEN_ESTIMATOR_BASELINE_COMMIT is not a pinned 40-hex commit: {sealed_pin!r}"
        )
    if dev_pin and sealed_pin and dev_pin != sealed_pin:
        errors.append(
            f"Conflicting runner freeze pins: dev={dev_pin} != sealed={sealed_pin}"
        )
    if expected_frozen_estimator_commit is not None:
        if not _HEX40_RE.match(expected_frozen_estimator_commit):
            errors.append(
                f"--expected-frozen-estimator-commit is not valid 40-hex: {expected_frozen_estimator_commit!r}"
            )
        else:
            if dev_pin and dev_pin != expected_frozen_estimator_commit:
                errors.append(f"Dev pin {dev_pin} != expected {expected_frozen_estimator_commit}")
            if sealed_pin and sealed_pin != expected_frozen_estimator_commit:
                errors.append(f"Sealed pin {sealed_pin} != expected {expected_frozen_estimator_commit}")

    # Verify pinned estimator commit is a genuine Git commit object (not a raw tree SHA),
    # is an ancestor of HEAD, and has identical `oci` tree to HEAD:oci.
    pin_oci_tree: str | None = None
    head_oci_tree: str | None = None
    if dev_pin and sealed_pin and dev_pin == sealed_pin and _HEX40_RE.match(dev_pin):
        h_oci = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD:oci"],
            capture_output=True,
            text=True,
            check=False,
        )
        if h_oci.returncode == 0:
            head_oci_tree = h_oci.stdout.strip()
        _, pin_oci_tree, pin_errs = _git_verify_commit_and_oci(repo, dev_pin, head_oci_tree)
        errors.extend(pin_errs)

    return {
        "name": "dual_runner_freeze_pins",
        "status": "PASS" if not errors else "FAIL",
        "round": round_num,
        "dev_runner_path": str(dev_runner.relative_to(repo)),
        "sealed_runner_path": str(sealed_runner.relative_to(repo)),
        "dev_pin": dev_pin,
        "sealed_pin": sealed_pin,
        "pin_oci_tree_sha1": pin_oci_tree,
        "head_oci_tree_sha1": head_oci_tree,
        "baseline_config_digests_verified": bool(baseline_digests_ok) if baseline_digests_checked > 0 else None,
        "errors": errors,
    }


def check_authorization_record(
    repo: Path,
    auth_record_path: Path | None,
    *,
    round_num: int = 10,
    expected_execution_host: str | None = None,
) -> dict[str, Any]:
    """AUD-WF-P0-01 + ASTRA11-M1-P0-07: Validate machine-verifiable oci_round_auth_v1 against live repo identity & artifacts."""
    if auth_record_path is None:
        return {
            "name": "authorization_record",
            "status": "SKIPPED",
            "reason": "--auth-record not supplied",
        }

    errors: list[str] = []
    if auth_record_path.is_symlink() or not auth_record_path.is_file():
        return {
            "name": "authorization_record",
            "status": "FAIL",
            "path": str(auth_record_path),
            "errors": [f"Authorization record not found or invalid file: {auth_record_path}"],
        }
    try:
        rec = _strict_rfc8259_loads(
            auth_record_path.read_text(encoding="utf-8"),
            label=f"authorization_record {auth_record_path}",
        )
    except Exception as exc:
        return {
            "name": "authorization_record",
            "status": "FAIL",
            "path": str(auth_record_path),
            "errors": [f"Failed parsing strict RFC-8259 JSON: {type(exc).__name__}: {exc}"],
        }
    if not isinstance(rec, dict):
        return {
            "name": "authorization_record",
            "status": "FAIL",
            "path": str(auth_record_path),
            "errors": ["Authorization record must be a JSON object"],
        }

    if rec.get("schema_version") != "oci_round_auth_v1":
        errors.append(f"Unexpected schema_version={rec.get('schema_version')!r} (expected 'oci_round_auth_v1')")
    rnd = rec.get("round")
    if type(rnd) is not int or rnd != int(round_num):
        errors.append(f"Invalid or mismatched integer round={rnd!r} (expected {int(round_num)})")
    milestone = rec.get("milestone")
    if milestone != "M4_SEALED_EVAL":
        errors.append(f"Invalid milestone={milestone!r} (expected exact 'M4_SEALED_EVAL')")

    ginfo = _git_info(repo)
    for k in ("execution_head", "frozen_estimator_commit", "oci_tree_sha1"):
        val = rec.get(k)
        if not _is_nonzero_hex40(val):
            errors.append(f"Invalid, zero, or missing 40-hex field {k!r}")
    if ginfo.get("ok"):
        if rec.get("execution_head") and rec.get("execution_head") != ginfo["head_sha"]:
            errors.append(f"execution_head {rec.get('execution_head')} != repo HEAD {ginfo['head_sha']}")
        if rec.get("oci_tree_sha1") and rec.get("oci_tree_sha1") != ginfo["oci_tree_sha1"]:
            errors.append(f"oci_tree_sha1 {rec.get('oci_tree_sha1')} != HEAD:oci {ginfo['oci_tree_sha1']}")
        est_c = rec.get("frozen_estimator_commit")
        if _is_nonzero_hex40(est_c):
            _, _, est_errs = _git_verify_commit_and_oci(repo, est_c, ginfo.get("oci_tree_sha1"))
            errors.extend(est_errs)
    else:
        errors.append(f"Cannot verify authorization git identity: {ginfo.get('error')}")

    locked = rec.get("locked_artifact_sha256s")
    expected_locked_paths = {
        "protocol": f"docs/swarm/round{int(round_num)}/protocol_r{int(round_num)}.md",
        "dgp_generator": f"benchmarks/swarm_bench_v1/adversarial_healthcare_r{int(round_num)}_dgps.py",
        "anti_cheating": "benchmarks/swarm_bench_v1/anti_cheating.py",
        "dev_runner": f"scripts/swarm/run_r{int(round_num)}_dev_sweep.py",
        "sealed_runner": f"scripts/swarm/run_r{int(round_num)}_sealed_eval.py",
    }
    if not isinstance(locked, dict):
        errors.append("Missing locked_artifact_sha256s object")
    else:
        extra_lk = sorted(set(locked.keys()) - set(expected_locked_paths.keys()))
        if extra_lk:
            errors.append(f"Unexpected locked_artifact_sha256s key(s): {extra_lk}")
        for lk, rel_p in expected_locked_paths.items():
            lv = locked.get(lk)
            if not _is_nonzero_hex64(lv):
                errors.append(f"locked_artifact_sha256s missing valid non-zero 64-hex digest for {lk!r}")
                continue
            art_file = repo / rel_p
            if not art_file.is_file():
                errors.append(f"locked_artifact_sha256s.{lk} target missing on disk: {rel_p}")
            else:
                disk_sha = _sha256_file(art_file)
                if disk_sha != lv:
                    errors.append(
                        f"locked_artifact_sha256s.{lk} ({lv}) != live {rel_p} SHA-256 ({disk_sha})"
                    )

    errors.extend(
        _validate_unanimous_verdicts(
            rec.get("verdicts"),
            field_label="verdicts",
            repo=repo,
            verify_report_paths=True,
            require_astra_cycles_cap=True,
            round_num=int(round_num),
            expected_head=str(rec.get("execution_head") or ""),
            expected_frozen_commit=str(rec.get("frozen_estimator_commit") or ""),
            expected_oci_tree=str(rec.get("oci_tree_sha1") or ""),
            require_canonical_report_evidence=True,
        )
    )

    pdd = rec.get("prior_dev_disposition")
    if not isinstance(pdd, dict) or pdd.get("status") not in ("COMPLETE_NO_FLAGS", "REVIEW_REQUIRED"):
        errors.append("Missing or invalid prior_dev_disposition (must be COMPLETE_NO_FLAGS or REVIEW_REQUIRED)")
    else:
        if not _is_nonzero_hex64(pdd.get("summary_sha256")):
            errors.append("prior_dev_disposition missing valid non-zero 64-hex summary_sha256")
        hdisp = pdd.get("human_disposition")
        if pdd.get("status") == "REVIEW_REQUIRED" and hdisp != "APPROVED":
            errors.append("prior_dev_disposition is REVIEW_REQUIRED without human_disposition == 'APPROVED'")
        elif pdd.get("status") == "COMPLETE_NO_FLAGS" and hdisp not in ("APPROVED", "N/A"):
            errors.append("prior_dev_disposition human_disposition must be 'APPROVED' or 'N/A'")

    custody = rec.get("claim_custody_authority")
    if not isinstance(custody, dict):
        errors.append("Missing claim_custody_authority object")
    else:
        dr_raw = custody.get("durable_root")
        exp_claim_dir = f".r{int(round_num)}_sealed_one_shot_claims"
        if not isinstance(dr_raw, str) or not dr_raw.strip():
            errors.append("claim_custody_authority missing non-empty 'durable_root'")
        else:
            dr_p = Path(dr_raw)
            if not dr_p.is_absolute() or ".." in dr_p.parts:
                errors.append(f"claim_custody_authority.durable_root must be canonical absolute path: {dr_raw!r}")
            elif dr_p.name != exp_claim_dir:
                errors.append(
                    f"claim_custody_authority.durable_root basename={dr_p.name!r} != {exp_claim_dir!r}"
                )
            elif _path_is_inside(dr_p, repo):
                errors.append(f"claim_custody_authority.durable_root must lie outside repo: {dr_raw!r}")
        eh_raw = custody.get("execution_host")
        if not isinstance(eh_raw, str) or not _AUTHORIZATION_HOST_RE.match(eh_raw):
            errors.append(f"claim_custody_authority invalid 'execution_host': {eh_raw!r}")
        elif expected_execution_host is not None and eh_raw != expected_execution_host.strip():
            errors.append(
                f"claim_custody_authority.execution_host={eh_raw!r} != expected {expected_execution_host.strip()!r}"
            )
        cm_raw = custody.get("continuity_mode")
        if not isinstance(cm_raw, str) or cm_raw not in _AUTHORIZATION_CONTINUITY_MODES:
            errors.append(
                f"claim_custody_authority.continuity_mode={cm_raw!r} not in {sorted(_AUTHORIZATION_CONTINUITY_MODES)}"
            )

    if rec.get("coordinator_authorization") != "[UNSEAL_AUTHORIZED]":
        errors.append("Missing coordinator_authorization == '[UNSEAL_AUTHORIZED]'")

    auth_dt, auth_err = _parse_utc_iso(rec.get("authorized_utc"), "authorized_utc")
    if auth_err:
        errors.append(auth_err)
    exp_dt, exp_err = _parse_utc_iso(rec.get("expires_utc"), "expires_utc")
    if exp_err:
        errors.append(exp_err)
    now_utc = dt.datetime.now(dt.timezone.utc)
    if auth_dt is not None and exp_dt is not None:
        if auth_dt >= exp_dt:
            errors.append("authorized_utc must be strictly earlier than expires_utc")
    if auth_dt is not None and auth_dt > now_utc:
        errors.append(f"Authorization record not yet valid (authorized_utc={rec.get('authorized_utc')!r} is in the future)")
    if exp_dt is not None and exp_dt <= now_utc:
        errors.append(f"Authorization record expired at {rec.get('expires_utc')}")

    return {
        "name": "authorization_record",
        "status": "PASS" if not errors else "FAIL",
        "path": str(auth_record_path),
        "errors": errors,
    }


def _is_known_py312_frozen_ast_mismatch(violations: list[dict[str, Any]], repo: Path) -> bool:
    if len(violations) != 2:
        return False
    uv3 = _locate_unified_v3(repo)
    if uv3 is None:
        return False
    try:
        lines = uv3.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return False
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


def check_ast_anti_cheating(
    repo: Path, *, skip_ast: bool, require_py313: bool, freeze_mode: bool
) -> dict[str, Any]:
    if skip_ast:
        if freeze_mode:
            return {
                "name": "repo_ast_anti_cheating",
                "status": "FAIL",
                "errors": ["--skip-ast is forbidden in --freeze-mode"],
            }
        return {
            "name": "repo_ast_anti_cheating",
            "status": "SKIPPED",
            "reason": "--skip-ast supplied",
        }

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    strict_py313 = require_py313 or freeze_mode
    if strict_py313 and sys.version_info < (3, 13):
        return {
            "name": "repo_ast_anti_cheating",
            "status": "FAIL",
            "python_version": py_ver,
            "errors": [
                f"Authoritative AST audit requires Python 3.13+, running Python {py_ver}; "
                f"re-run with ~/thisenv/bin/python."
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

    try:
        report = audit_estimator_source([target_dir])
    except Exception as exc:
        return {
            "name": "repo_ast_anti_cheating",
            "status": "FAIL",
            "python_version": py_ver,
            "errors": [f"audit_estimator_source raised {type(exc).__name__}: {exc}"],
        }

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

    if sys.version_info < (3, 13) and not strict_py313 and _is_known_py312_frozen_ast_mismatch(violations, repo):
        return {
            "name": "repo_ast_anti_cheating",
            "status": "WARN",
            "python_version": py_ver,
            "files_checked": len(report.files_checked),
            "violations_count": len(violations),
            "warning": (
                "Python < 3.13 ast.dump() mismatch on the 2 frozen unified_v3.py fk.mu0_q/fk.mu1_q lines "
                "(0 real violations across all 31 files). Re-run with Python 3.13 (~/thisenv/bin/python --freeze-mode) "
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
        description="Verify round hygiene, complete retirement registry, V35_BASE digest, legacy hashes, freeze identity, and AST anti-cheating."
    )
    parser.add_argument("--repo", type=Path, default=Path("."), help="Repository or worktree path (default: .)")
    parser.add_argument("--freeze-worktree", type=Path, default=None, help="Freeze worktree to bind and verify spotless")
    parser.add_argument("--freeze-mode", action="store_true", help="Authoritative M3 freeze mode: detached HEAD, Py3.13, 0 skipped, pre/post spotless")
    parser.add_argument("--expected-commit", type=str, default=None, help="Expected 40-hex git HEAD SHA-1")
    parser.add_argument("--expected-oci-tree", type=str, default=None, help="Expected 40-hex git HEAD:oci tree SHA-1")
    parser.add_argument("--check-runner-pins", action="store_true", help="Verify BOTH dev adjudicator & sealed runner freeze commits")
    parser.add_argument("--round", type=int, default=10, help="Round number for --check-runner-pins (default: 10)")
    parser.add_argument("--expected-frozen-estimator-commit", type=str, default=None, help="Expected 40-hex frozen estimator commit pinned in both runners")
    parser.add_argument("--auth-record", type=Path, default=None, help="Optional authorization_rN.json to validate against repo identity")
    parser.add_argument("--expected-execution-host", type=str, default=None, help="Optional expected execution_host bound in --auth-record")
    parser.add_argument(
        "--expected-default-preset",
        type=str,
        default=ACTIVE_PROMOTED_DEFAULT_PRESET,
        help=f"Expected active default preset on UnifiedCausalPipelineV35.__init__ (default: {ACTIVE_PROMOTED_DEFAULT_PRESET})",
    )
    parser.add_argument("--allow-promoted", action="store_true", help="Allow UnifiedCausalPipelineV35 default != V35_BASE")
    parser.add_argument("--promotion-auth-record", type=Path, default=None, help="Promotion auth record (auto-resolved for promoted round10_unified)")
    parser.add_argument("--require-py313", action="store_true", help="Require Python 3.13+ for strict frozen AST verification")
    parser.add_argument("--strict-all-oci", action="store_true", help="Scan entire oci/ tree (incl. legacy V1/V2) with no historical exemptions")
    parser.add_argument("--skip-ast", action="store_true", help="Skip AST audit_estimator_source (non-authoritative fast check; forbidden in --freeze-mode)")
    parser.add_argument("--json", action="store_true", help="Print JSON summary only to stdout")
    parser.add_argument("--json-out", type=Path, default=None, help="Save JSON report outside protected worktrees")
    args = parser.parse_args(argv)

    repo = args.repo.resolve()
    freeze_path = args.freeze_worktree.resolve() if args.freeze_worktree is not None else None
    json_out = args.json_out.resolve() if args.json_out is not None else None

    checks: list[dict[str, Any]] = []

    c_reg, retired = check_anti_cheating_and_retired(repo)
    checks.append(c_reg)

    c_leg, verified_legacy = check_legacy_file_hashes(repo)
    checks.append(c_leg)

    checks.append(
        check_zero_retired_refs_in_oci(repo, retired, verified_legacy, strict_all_oci=args.strict_all_oci)
    )
    checks.append(check_zero_np_empty(repo, verified_legacy, strict_all_oci=args.strict_all_oci))
    checks.append(
        check_default_preset(
            repo,
            expected_default_preset=args.expected_default_preset,
            allow_promoted=args.allow_promoted,
            freeze_mode=args.freeze_mode,
            promotion_auth_record=args.promotion_auth_record.resolve() if args.promotion_auth_record else None,
            retired_suites=retired,
        )
    )
    c_freeze, _ = check_freeze_identity_and_cleanliness(
        repo,
        freeze_path,
        freeze_mode=args.freeze_mode,
        expected_commit=args.expected_commit,
        expected_oci_tree=args.expected_oci_tree,
        json_out=json_out,
    )
    checks.append(c_freeze)
    c_pins = check_runner_freeze_pins(
        repo,
        enabled=args.check_runner_pins,
        round_num=args.round,
        expected_frozen_estimator_commit=args.expected_frozen_estimator_commit,
    )
    checks.append(c_pins)
    c_auth = check_authorization_record(
        repo,
        args.auth_record.resolve() if args.auth_record is not None else None,
        round_num=args.round,
        expected_execution_host=args.expected_execution_host,
    )
    checks.append(c_auth)
    checks.append(
        check_ast_anti_cheating(
            repo,
            skip_ast=args.skip_ast,
            require_py313=args.require_py313,
            freeze_mode=args.freeze_mode,
        )
    )

    def _recheck_post_cleanliness(stage_label: str) -> None:
        if freeze_path is None and not args.freeze_mode:
            return
        target_freeze = freeze_path if freeze_path is not None else repo
        post_repo = _git_info(repo)
        post_freeze = post_repo if target_freeze.resolve() == repo.resolve() else _git_info(target_freeze)
        post_errors: list[str] = []
        if post_repo.get("ok") and post_repo["status_bytes"] != 0:
            post_errors.append(f"--repo dirty {stage_label} ({post_repo['status_bytes']} bytes)")
        if post_freeze.get("ok") and post_freeze["status_bytes"] != 0:
            post_errors.append(f"--freeze-worktree dirty {stage_label} ({post_freeze['status_bytes']} bytes)")
        c_freeze["repo_status_bytes_post"] = post_repo.get("status_bytes")
        c_freeze["freeze_status_bytes_post"] = post_freeze.get("status_bytes")
        if post_errors:
            c_freeze["errors"].extend(post_errors)
            c_freeze["status"] = "FAIL"

    # Post-check cleanliness re-verification (guarantees running checks left 0 dirty bytes).
    _recheck_post_cleanliness("post-audit")

    def _build_payload() -> tuple[dict[str, Any], bool, bool, list[str], list[str], list[str]]:
        failed_l = [c["name"] for c in checks if c["status"] == "FAIL"]
        warned_l = [c["name"] for c in checks if c["status"] == "WARN"]
        skipped_l = [c["name"] for c in checks if c["status"] == "SKIPPED"]
        overall_ok = len(failed_l) == 0
        auth_freeze_ok = bool(
            args.freeze_mode
            and overall_ok
            and not warned_l
            and sys.version_info >= (3, 13)
            and c_freeze.get("status") == "PASS"
            and c_freeze.get("repo_detached_head") is True
            and c_freeze.get("detached_head") is True
            and args.expected_commit is not None
            and args.expected_oci_tree is not None
            and "repo_ast_anti_cheating" not in skipped_l
        )
        pl = {
            "repo": str(repo),
            "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "freeze_mode": bool(args.freeze_mode),
            "passed": overall_ok,
            "authoritative_freeze_passed": auth_freeze_ok,
            "runner_pins_verified": c_pins.get("status") == "PASS",
            "auth_record_verified": c_auth.get("status") == "PASS",
            "failed_checks": failed_l,
            "warned_checks": warned_l,
            "skipped_checks": skipped_l,
            "checks": checks,
        }
        return pl, overall_ok, auth_freeze_ok, failed_l, warned_l, skipped_l

    payload, overall_passed, authoritative_freeze_passed, failed, warned, skipped = _build_payload()

    if json_out is not None:
        # Refuse to write inside protected repo/freeze worktree even if validation failed above.
        target_freeze = freeze_path if freeze_path is not None else repo
        if not _path_is_inside(json_out, repo) and not _path_is_inside(json_out, target_freeze):
            json_out.parent.mkdir(parents=True, exist_ok=True)
            tmp = json_out.with_suffix(json_out.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
            tmp.replace(json_out)
            # Re-verify cleanliness AFTER writing --json-out (catches symlink/bind-mount pollution).
            _recheck_post_cleanliness("post-json-out")
            payload, overall_passed, authoritative_freeze_passed, failed, warned, skipped = _build_payload()

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=False))
    else:
        print(f"Round Hygiene Check — {repo} (Python {payload['python_version']}, freeze_mode={args.freeze_mode})")
        print("-" * 76)
        for c in checks:
            tag = c["status"]
            name = c["name"]
            detail = ""
            if name == "anti_cheating_and_retired_registry":
                detail = (
                    f"retired={c['retired_sealed_count']} "
                    f"active_fresh={len(c['active_fresh_sealed_suites']) if c['active_fresh_sealed_suites'] is not None else 'MISSING'} "
                    f"active_specs={len(c['active_suite_specs_keys']) if c['active_suite_specs_keys'] is not None else 'MISSING'}"
                )
            elif name == "legacy_v1_v2_hash_authentication":
                detail = f"verified={c['verified_count']}/{c['expected_count']} modified={len(c['modified_legacy_files'])}"
            elif name == "zero_retired_refs_in_oci":
                detail = (
                    f"retired_hits={len(c.get('retired_ref_hits', []))} "
                    f"active_benchmarks_imports={len(c.get('benchmarks_imports', []))} "
                    f"(auth_legacy_schema={len(c.get('authenticated_legacy_schema_imports', []))})"
                )
            elif name == "zero_np_empty_ast":
                leg = c.get("authenticated_legacy_v1_v2_counts", {})
                detail = (
                    f"active_hits={c.get('active_hits_count', 0)} "
                    f"(scanned={c.get('active_files_scanned', 0)}, "
                    f"auth_legacy_v1_v2={sum(leg.values())} across {len(leg)} files)"
                )
            elif name == "default_preset_and_archival_digests":
                detail = (
                    f"default={c.get('expected_default_preset')}({(c.get('actual_config_sha256') or 'NONE')[:12]}) "
                    f"v35_base={(c.get('v35_base_config_sha256') or 'NONE')[:12]}({c.get('v35_base_digest_match')}) "
                    f"r9={(c.get('round9_unified_config_sha256') or 'NONE')[:12]}({c.get('round9_digest_match')}) "
                    f"promo_auth={c.get('promotion_auth_verified')}"
                )
            elif name == "freeze_identity_and_cleanliness":
                if tag == "SKIPPED":
                    detail = c.get("reason", "")
                else:
                    detail = (
                        f"head={(c.get('head_sha') or '')[:12]} detached={c.get('detached_head')} "
                        f"dirty_pre={c.get('freeze_status_bytes_pre')} dirty_post={c.get('freeze_status_bytes_post')}"
                    )
            elif name == "dual_runner_freeze_pins":
                detail = (
                    c.get("reason", "")
                    if tag == "SKIPPED"
                    else f"dev={(c.get('dev_pin') or 'NONE')[:12]} sealed={(c.get('sealed_pin') or 'NONE')[:12]}"
                )
            elif name == "authorization_record":
                detail = c.get("reason", "") if tag == "SKIPPED" else str(c.get("path", ""))
            elif name == "repo_ast_anti_cheating":
                detail = (
                    c.get("reason", "")
                    if tag == "SKIPPED"
                    else f"files={c.get('files_checked', 0)} violations={c.get('violations_count', 0)}"
                )
            print(f"  [{tag:7s}] {name}: {detail}")
            if c.get("warning"):
                print(f"            WARNING: {c['warning']}")
            for err in c.get("errors", []):
                print(f"            ERROR: {err}")
        print("-" * 76)
        if not overall_passed:
            verdict = f"FAIL ({', '.join(failed)})"
        elif authoritative_freeze_passed:
            verdict = "PASS (AUTHORITATIVE FREEZE)"
        elif warned or skipped:
            parts = []
            if warned:
                parts.append(f"warnings: {', '.join(warned)}")
            if skipped:
                parts.append(f"skipped: {', '.join(skipped)}")
            verdict = f"PASS (NON-AUTHORITATIVE: {'; '.join(parts)})"
        else:
            verdict = "PASS (NON-FREEZE MODE)"
        print(f"OVERALL: {verdict}")

    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
