"""Explicitly loaded operator plugins.

:func:`load_plugins` imports every ``*.py`` file of a directory (sorted by name). Each
file defines ``OPS_EXTRA = {name: OpSpec(...)}``; every entry is registered in
:data:`causal_programs.expr.OPS` as ``plugin.<file stem>.<name>``. Nothing is loaded
at import time. A grammar gives plugin ops probability only when its ``op_alpha``
names the namespaced op; otherwise programs using them are out of support.

Example plugin file ``cubes.py``::

    from causal_programs.expr import OpSpec
    OPS_EXTRA = {"cube": OpSpec("cube", 1, (), lambda z: z ** 3, "cube of the argument")}

registers ``plugin.cubes.cube`` (``{"op": "plugin.cubes.cube", "arg": E}``).

Plugin files are checked before import (:func:`check_plugin_source`): they may import only
``numpy``, ``math``, ``causal_programs.expr``, ``causal_programs.schema``, and
``__future__``; may not call ``open``, ``exec``, ``eval``, ``compile``, ``__import__``,
``getattr`` and similar builtins; may not touch attributes that start with an underscore;
and may not use numpy's file, ctypes, or testing interfaces. Operators are pure numeric
functions, so nothing else is needed. ``trusted=True`` skips the check for code the
repository itself ships.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import importlib.util
import re
from collections.abc import Iterable, Mapping
from pathlib import Path

from .expr import BUILTIN_OP_NAMES, OPS, OpSpec
from .schema import ParamSpec

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# Registered plugin ops: the SHA-256 of the source file that defined each, and how many
# load_plugins calls hold it (unload_plugins removes an op when its last holder lets go).
_SOURCE_SHA: dict[str, str] = {}
_HOLDERS: dict[str, int] = {}

__all__ = ["check_plugin_source", "load_plugins", "unload_plugins"]

_ALLOWED_IMPORTS = {"numpy", "math", "__future__", "causal_programs.expr", "causal_programs.schema"}
_FORBIDDEN_NAMES = {
    "open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr",
    "setattr", "delattr", "input", "breakpoint", "help", "memoryview", "__builtins__", "__loader__",
    "__spec__", "importlib", "os", "sys", "subprocess", "pathlib", "shutil", "io", "builtins",
}
_FORBIDDEN_ATTRIBUTES = {
    "load", "save", "savez", "savez_compressed", "loadtxt", "savetxt", "genfromtxt", "fromfile",
    "tofile", "memmap", "fromregex", "DataSource", "ctypeslib", "ctypes", "lib", "f2py", "distutils",
    "testing", "show_config", "show_runtime", "info", "source", "lookfor", "dump", "dumps",
    "format", "format_map",
}


def check_plugin_source(source: str, name: str = "<plugin>") -> None:
    """Raise ``ValueError`` unless ``source`` stays within the plugin allowlist."""

    try:
        tree = ast.parse(source, filename=name)
    except SyntaxError as exc:
        raise ValueError(f"plugin {name}: {exc}") from None
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                raise ValueError(f"plugin {name}: relative imports are not allowed")
            modules = [node.module or ""]
        else:
            modules = []
        for module in modules:
            if module not in _ALLOWED_IMPORTS:
                raise ValueError(f"plugin {name}: import of {module!r} is not allowed")
        if isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
            raise ValueError(f"plugin {name}: name {node.id!r} is not allowed")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in _FORBIDDEN_ATTRIBUTES):
            raise ValueError(f"plugin {name}: attribute {node.attr!r} is not allowed")
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            raise ValueError(f"plugin {name}: global and nonlocal statements are not allowed")  # noqa: TRY004
        if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)) and (
                "__" in node.value if isinstance(node.value, str) else b"__" in node.value):
            raise ValueError(f"plugin {name}: string constants containing '__' are not allowed")


def load_plugins(path: str | Path, *, replace: bool = False, trusted: bool = False) -> list[str]:
    """Import the plugin files in ``path`` and register their ops; returns the op names held.

    Each file is checked with :func:`check_plugin_source` first unless ``trusted``. An op
    already registered from a file with the same bytes is kept and held once more (each
    :func:`unload_plugins` call releases one hold; the op is removed with the last), so
    loading the same plugin twice is safe. Raises ``ValueError`` for a missing directory, a
    file outside the source allowlist, a file stem or op name that is not an identifier, an
    arity other than 1 or 2, or an op name already registered from different source (unless
    ``replace``), and ``TypeError`` for a file without an ``OPS_EXTRA`` mapping of
    :class:`OpSpec` values with ``ParamSpec`` parameters.
    """
    directory = Path(path)
    if not directory.is_dir():
        raise ValueError(f"plugin directory {directory} does not exist")
    registered: list[str] = []
    for file in sorted(directory.glob("*.py")):
        stem = file.stem
        if not _IDENT.match(stem):
            raise ValueError(f"plugin file name {file.name!r} must be a Python identifier")
        raw = file.read_bytes()
        file_sha = hashlib.sha256(raw).hexdigest()
        if not trusted:
            check_plugin_source(raw.decode("utf-8"), file.name)
        spec = importlib.util.spec_from_file_location(f"causal_programs_plugin_{stem}", file)
        if spec is None or spec.loader is None:
            raise ValueError(f"cannot import plugin {file}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        extra = getattr(module, "OPS_EXTRA", None)
        if not isinstance(extra, Mapping):
            raise TypeError(f"plugin {file.name} must define OPS_EXTRA = {{name: OpSpec(...)}}")
        for name, op in extra.items():
            if not isinstance(name, str) or not _IDENT.match(name):
                raise ValueError(f"plugin {file.name}: op name {name!r} must be an identifier")
            if not isinstance(op, OpSpec) or not callable(op.fn):
                raise TypeError(f"plugin {file.name}: {name!r} must be an OpSpec with a callable fn")
            if not all(isinstance(p, ParamSpec) for p in op.params):
                raise TypeError(f"plugin {file.name}: {name!r} params must be ParamSpec values")
            if op.arity not in (1, 2):
                raise ValueError(f"plugin {file.name}: {name!r} must have arity 1 or 2")
            full = f"plugin.{stem}.{name}"
            if full in OPS and not replace:
                if _SOURCE_SHA.get(full) != file_sha:
                    raise ValueError(f"op {full!r} is already registered")
                _HOLDERS[full] = _HOLDERS.get(full, 0) + 1
            else:
                OPS[full] = dataclasses.replace(op, name=full)
                _SOURCE_SHA[full] = file_sha
                _HOLDERS[full] = 1
            registered.append(full)
    return registered


def unload_plugins(names: Iterable[str]) -> None:
    """Release one hold on each plugin op, removing it with the last (built-in ops cannot be
    removed)."""
    for name in names:
        if name in BUILTIN_OP_NAMES or not name.startswith("plugin."):
            raise ValueError(f"{name!r} is not a plugin op")
        left = _HOLDERS.get(name, 1) - 1
        if left > 0:
            _HOLDERS[name] = left
            continue
        _HOLDERS.pop(name, None)
        _SOURCE_SHA.pop(name, None)
        OPS.pop(name, None)
