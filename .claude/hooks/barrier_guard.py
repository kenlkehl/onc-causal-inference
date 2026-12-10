#!/usr/bin/env python3
"""PreToolUse guard for the prior-rounds information barriers.

The prior-rounds skill (`.claude/skills/prior-rounds/SKILL.md`) runs three kinds of
subagent that must not see each other's work: the prior designer (writes the training
library), the held-out challenger (writes held-out mechanisms after the library is
frozen), and the reserve author (writes the long-lived reserve once). Each subagent
definition in `.claude/agents/` registers this script as a PreToolUse hook with its
role name:

    python3 .claude/hooks/barrier_guard.py heldout-challenger

The hook reads the tool call (JSON on stdin) and exits 2 with a reason on stderr when
the call would touch a path the role may not see; Claude Code then blocks the call.
Rules live in `barrier_policy.json` beside this file. An untracked
`barrier_policy.local.json` may add machine-specific paths (for example the absolute
sealed root) without committing them.

Policy modes:

* ``allowlist`` roles may read and search only under ``read_allow`` paths, write only
  under ``write_allow`` paths, and run only Bash commands whose every ``&&``-separated
  segment matches one of ``bash_allow`` (regular expressions after ``{REPO}``,
  ``{WORKSPACE}`` and ``{PY}`` substitution). Pipes, ``;``, ``||``, backticks,
  redirections, quoting, globbing, and variable or tilde expansion (other than the
  ``~/thisenv`` interpreter) are refused, every argument that names an existing path
  or contains ``/`` must lie under the role's readable paths, and environment
  prefixes are limited to ``ALLOWED_ENV`` (``PYTHONPATH`` only as the repository root,
  ``OCI_ROUNDS_WORKSPACE`` only as the current workspace).
* ``denylist`` roles may do anything except touch ``deny`` paths; a Bash command is
  refused when it mentions a denied path (absolute or repository-relative).

Every role also refuses the sealed roots (``sealed_roots``, ``$OCI_HELDOUT_ORACLE_ROOT``)
and any path inside a directory that holds a ``SEALED`` marker. The check is a barrier
against accidental exposure between cooperating agents, not a security boundary.

When the hook input carries an ``agent_type`` that differs from the role, the call
belongs to another agent and is allowed.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
POLICY_FILE = HERE / "barrier_policy.json"
LOCAL_POLICY_FILE = HERE / "barrier_policy.local.json"

PATH_KEYS = {
    "Read": ("file_path",),
    "Edit": ("file_path",),
    "MultiEdit": ("file_path",),
    "Write": ("file_path",),
    "NotebookEdit": ("notebook_path",),
    "Grep": ("path",),
    "Glob": ("path",),
}
WRITE_TOOLS = {"Edit", "MultiEdit", "Write", "NotebookEdit"}
SHELL_TOOLS = {"Bash"}
FORBIDDEN_SHELL = re.compile(r"(;|\|\||\||`|\$\(|>|<)")
# Characters that let the shell rewrite an argument after the hook has seen it.
EXPANSION_CHARS = re.compile(r"[*?\[\]{}$'\"\\~!]")
PY_SPELLINGS = ("~/thisenv/bin/python3", "~/thisenv/bin/python")
ALLOWED_ENV = {"OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "CUDA_VISIBLE_DEVICES",
               "PYTHONPATH", "OCI_ROUNDS_WORKSPACE"}
_ENV_ASSIGN = re.compile(r"^([A-Z_][A-Z0-9_]*)=(.*)$")


class Denied(Exception):
    """A tool call the role may not make."""


def _expand(value: str) -> str:
    return os.path.expandvars(os.path.expanduser(value))


def workspace_root() -> Path:
    return Path(_expand(os.environ.get("OCI_ROUNDS_WORKSPACE", "/tmp/oci_rounds"))).resolve()


def load_policy(policy_file: Path = POLICY_FILE, local_file: Path = LOCAL_POLICY_FILE) -> dict[str, Any]:
    policy = json.loads(policy_file.read_text(encoding="utf-8"))
    if policy.get("schema") != "barrier_policy_v1":
        raise ValueError(f"{policy_file}: unknown schema {policy.get('schema')!r}")
    if local_file.is_file():
        local = json.loads(local_file.read_text(encoding="utf-8"))
        policy["sealed_roots"] = list(policy.get("sealed_roots", [])) + list(local.get("sealed_roots", []))
        for role, extra in (local.get("roles") or {}).items():
            base = policy["roles"].setdefault(role, {})
            for key, values in extra.items():
                base[key] = list(base.get(key, [])) + list(values)
    return policy


def _absolute(path: str, cwd: Path) -> Path:
    expanded = Path(_expand(path))
    if not expanded.is_absolute():
        expanded = cwd / expanded
    return Path(os.path.normpath(str(expanded)))


def _pattern_paths(patterns: list[str], workspace: Path) -> list[str]:
    out: list[str] = []
    for pattern in patterns:
        text = pattern.replace("{WORKSPACE}", str(workspace)).replace("{REPO}", str(REPO))
        text = _expand(text)
        if "$" in text:
            continue  # unset environment variable
        if not os.path.isabs(text):
            text = str(REPO / text)
        out.append(os.path.normpath(text) + ("/" if pattern.endswith("/") else ""))
    return out


def _under(path: Path, patterns: list[str]) -> bool:
    text = str(path)
    for pattern in patterns:
        base = pattern.rstrip("/")
        if any(ch in base for ch in "*?["):
            if fnmatch.fnmatch(text, base) or fnmatch.fnmatch(text, base + "/*"):
                return True
            continue
        if text == base or text.startswith(base + "/"):
            return True
    return False


def _sealed_marker(path: Path) -> bool:
    for parent in (path, *path.parents):
        try:
            if (parent / "SEALED").is_file():
                return True
        except OSError:
            return True
    return False


def _sealed_roots(policy: Mapping[str, Any], workspace: Path) -> list[str]:
    roots = list(policy.get("sealed_roots", []))
    if os.environ.get("OCI_HELDOUT_ORACLE_ROOT"):
        roots.append(os.environ["OCI_HELDOUT_ORACLE_ROOT"])
    return _pattern_paths(roots, workspace)


def _path_fragments(patterns: list[str]) -> list[str]:
    """Absolute and repository-relative spellings of each path, for Bash matching."""

    fragments: list[str] = []
    repo = str(REPO) + "/"
    for pattern in patterns:
        base = pattern.rstrip("/")
        static = re.split(r"[*?\[]", base, maxsplit=1)[0].rstrip("/")
        if not static:
            continue
        fragments.append(static)
        if static.startswith(repo):
            rel = static[len(repo):]
            if rel:
                fragments.append(rel)
    return fragments


def _check_path(role: str, rules: Mapping[str, Any], tool: str, path: Path, sealed: list[str],
                workspace: Path) -> None:
    if _under(path, sealed) or _sealed_marker(path):
        raise Denied(f"{role}: {path} is inside a sealed root")
    deny = _pattern_paths(rules.get("deny", []), workspace)
    if _under(path, deny):
        raise Denied(f"{role}: {path} is behind the {role} information barrier")
    if rules.get("mode") == "allowlist":
        key = "write_allow" if tool in WRITE_TOOLS else "read_allow"
        allow = _pattern_paths(rules.get(key, []), workspace)
        if tool not in WRITE_TOOLS:
            allow += _pattern_paths(rules.get("write_allow", []), workspace)
        if not _under(path, allow):
            raise Denied(f"{role}: {tool} on {path} is outside the paths this role may use")


def _check_bash(role: str, rules: Mapping[str, Any], command: str, sealed: list[str], workspace: Path,
                cwd: Path | None = None) -> None:
    deny_paths = _pattern_paths(rules.get("deny", []), workspace) + sealed
    lowered = command
    for fragment in _path_fragments(deny_paths) + ["OCI_HELDOUT_ORACLE_ROOT"]:
        if fragment and fragment in lowered:
            raise Denied(f"{role}: the command mentions {fragment!r}, which is behind the barrier")
    if rules.get("mode") != "allowlist":
        return
    if FORBIDDEN_SHELL.search(command):
        raise Denied(f"{role}: pipes, ';', '||', redirections and command substitution are not allowed")
    stripped = command
    for spelling in PY_SPELLINGS:
        stripped = stripped.replace(spelling, "")
    if EXPANSION_CHARS.search(stripped):
        raise Denied(f"{role}: quoting, globbing, and variable or tilde expansion are not allowed")
    home_py = re.escape(str(Path.home() / "thisenv" / "bin"))
    py = rf"(?:~/thisenv/bin/python3?|{home_py}/python3?|python3?)"
    patterns = [
        re.compile(p.replace("{REPO}", re.escape(str(REPO))).replace("{WORKSPACE}", re.escape(str(workspace)))
                   .replace("{PY}", py))
        for p in rules.get("bash_allow", [])
    ]
    cwd = cwd or Path(os.getcwd())
    for segment in (s.strip() for s in command.split("&&")):
        if not segment:
            continue
        if not any(p.fullmatch(segment) for p in patterns):
            raise Denied(f"{role}: command segment {segment!r} is not on this role's allowlist")
        cwd = _check_segment_arguments(role, rules, segment, cwd, sealed, workspace)


def _check_segment_arguments(role: str, rules: Mapping[str, Any], segment: str, cwd: Path,
                             sealed: list[str], workspace: Path) -> Path:
    """Check environment prefixes and path arguments of one allowlisted segment.

    Returns the working directory after the segment (``cd`` changes it).
    """
    tokens = segment.split()
    while tokens and _ENV_ASSIGN.match(tokens[0]):
        name, value = _ENV_ASSIGN.match(tokens.pop(0)).groups()
        if name not in ALLOWED_ENV:
            raise Denied(f"{role}: environment variable {name} may not be set")
        if name == "PYTHONPATH" and _absolute(value, cwd) != REPO:
            raise Denied(f"{role}: PYTHONPATH may only be the repository root")
        if name == "OCI_ROUNDS_WORKSPACE" and _absolute(value, cwd) != workspace:
            raise Denied(f"{role}: OCI_ROUNDS_WORKSPACE may only be the current workspace")
        if name not in {"PYTHONPATH", "OCI_ROUNDS_WORKSPACE"} and not re.fullmatch(r"[0-9,]*", value):
            raise Denied(f"{role}: {name} must be a number or a device list")
    if not tokens:
        return cwd
    if tokens[0] == "cd":
        return _absolute(tokens[1], cwd) if len(tokens) > 1 else cwd
    for token in tokens[1:]:
        value = token.split("=", 1)[1] if token.startswith("--") and "=" in token else token
        if not value or value.startswith("-"):
            continue
        candidate = _absolute(value, cwd)
        if "/" in value or candidate.exists():
            _check_path(role, rules, "Read", candidate, sealed, workspace)
    return cwd


def decide(role: str, payload: Mapping[str, Any], policy: Mapping[str, Any]) -> None:
    """Raise `Denied` when `role` may not make the tool call in `payload`."""

    agent_type = payload.get("agent_type")
    if agent_type and agent_type != role:
        return
    rules = (policy.get("roles") or {}).get(role)
    if rules is None:
        raise Denied(f"no barrier policy for role {role!r}")
    workspace = workspace_root()
    sealed = _sealed_roots(policy, workspace)
    tool = str(payload.get("tool_name", ""))
    tool_input = payload.get("tool_input") or {}
    cwd = Path(str(payload.get("cwd") or os.getcwd()))
    if tool in PATH_KEYS:
        paths = [tool_input.get(k) for k in PATH_KEYS[tool] if tool_input.get(k)]
        if tool in ("Grep", "Glob") and not paths:
            paths = [str(cwd)]
        for raw in paths:
            _check_path(role, rules, tool, _absolute(str(raw), cwd), sealed, workspace)
        if tool == "Glob" and tool_input.get("pattern"):
            base = _absolute(str(paths[0]), cwd)
            _check_path(role, rules, tool, _absolute(str(tool_input["pattern"]), base), sealed, workspace)
    elif tool in SHELL_TOOLS:
        _check_bash(role, rules, str(tool_input.get("command", "")), sealed, workspace, cwd)
    elif tool in set(rules.get("deny_tools", [])):
        raise Denied(f"{role}: the {tool} tool is not available to this role")


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: barrier_guard.py ROLE", file=sys.stderr)
        return 2
    try:
        payload = json.load(sys.stdin)
        decide(argv[1], payload, load_policy())
    except Denied as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - any failure must block the call (fail closed)
        print(f"barrier guard error ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
