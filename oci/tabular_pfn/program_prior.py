"""Load pinned priors and route explicit historical replay requests."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from causal_programs.unified import SCHEMA as UNIFIED_SCHEMA
from causal_programs.unified import UnifiedPrior

from .prior import PriorConfig

if TYPE_CHECKING:
    from .historical_programs import Library

REPO_ROOT = Path(__file__).resolve().parents[2]
#: ``family`` value that makes the training monitor draw small-P monitor studies.
SMALL_P_MONITOR_FAMILY = "small_p_monitor"
_LIBRARY_CACHE: dict[str, Library | UnifiedPrior] = {}


class LibraryError(ValueError):
    """A program library file is not valid."""


def resolve_library_path(path: str | Path) -> Path:
    """Absolute path of a library file: absolute paths as given; relative paths against the
    current directory when the file exists there, else against the repository root."""
    p = Path(path)
    if p.is_absolute():
        candidates = [p]
    else:
        candidates = [Path.cwd() / p, REPO_ROOT / p]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(
        f"prior library {str(path)!r} not found (tried {[str(c) for c in candidates]})"
    )


def _read_bytes(path: Path) -> bytes:
    # The /data1 mount occasionally fails a read with a transient PermissionError.
    for attempt in range(4):
        try:
            return path.read_bytes()
        except PermissionError:
            if attempt == 3:
                raise
            time.sleep(0.5 * (attempt + 1))
    raise AssertionError("unreachable")


def library_sha256(path: str | Path) -> str:
    """SHA-256 of a library file's bytes."""
    return hashlib.sha256(_read_bytes(resolve_library_path(path))).hexdigest()


def library_record_programs(library: Library | UnifiedPrior) -> list[dict[str, Any]]:
    """The library's Stream-C record programs (``name``, ``weight``, ``program``, ``program_sha256``)."""
    if isinstance(library, UnifiedPrior):
        return []
    return [dict(e) for e in library.stream_c.get("record_programs") or []]


def load_library(path: str | Path, *, use_cache: bool = True) -> Library | UnifiedPrior:
    """Load a frozen unified or program-library prior (cached per resolved path, size, and mtime).

    Every external macro must be ``legacy:<family>`` for a family in
    :data:`~oci.tabular_pfn.prior.DGP_FAMILIES`; named programs must be distinct tabular
    programs. Raises :class:`LibraryError` for an invalid file.
    """
    resolved = resolve_library_path(path)
    stat = resolved.stat()
    key = f"{resolved}|{stat.st_mtime_ns}|{stat.st_size}"
    if use_cache and key in _LIBRARY_CACHE:
        return _LIBRARY_CACHE[key]
    data = _read_bytes(resolved)
    try:
        raw = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LibraryError(f"{resolved}: not valid JSON: {exc}") from exc
    sha = hashlib.sha256(data).hexdigest()
    if isinstance(raw, dict) and raw.get("schema") in (UNIFIED_SCHEMA, "unified_prior_v1"):
        try:
            lib = UnifiedPrior.parse(raw, resolved, sha)
        except ValueError as exc:
            raise LibraryError(f"{resolved}: {exc}") from exc
    else:
        from .historical_programs import _parse_library

        lib = _parse_library(raw, resolved, sha)
    if use_cache:
        _LIBRARY_CACHE[key] = lib
    return lib


def record_sampler(library: Library | UnifiedPrior):
    """Record adapters use a unified prior directly or a legacy program callable."""
    from functools import partial

    return (
        library
        if isinstance(library, UnifiedPrior)
        else partial(sample_library_program, library)
    )


def sample_library_program(library, rng, *, max_tries=50):
    from .historical_programs import sample_library_program as replay

    return replay(library, rng, max_tries=max_tries)


def sample_library_study(
    seed, n_total, *, library, prior, num_features=None, include_conversion_effect=False, n_ctx=None
):
    if isinstance(library, UnifiedPrior):
        from .unified_prior import sample_unified_study as sample
    else:
        from .historical_programs import sample_library_study as sample
    return sample(
        seed,
        n_total,
        library=library,
        prior=prior,
        num_features=num_features,
        include_conversion_effect=include_conversion_effect,
        **({"n_ctx": n_ctx} if isinstance(library, UnifiedPrior) else {}),
    )


def sample_small_p_monitor_study(
    seed, n_total, *, library, max_p=5, max_tries=500, prior=None, n_ctx=None
):
    if isinstance(library, UnifiedPrior):
        p = int(np.random.default_rng(seed).integers(1, max_p + 1))
        study = sample_library_study(
            seed, n_total, library=library, prior=prior or PriorConfig(), num_features=p, n_ctx=n_ctx
        )
        study["meta"]["monitor"] = "small_p"
        return study
    from .historical_programs import sample_small_p_monitor_study as replay

    return replay(
        seed, n_total, library=library, max_p=max_p, max_tries=max_tries, prior=prior
    )


def library_small_p_fractions(
    library: Library | UnifiedPrior,
    prior: PriorConfig,
    n: int = 2000,
    seed: int = 0,
    *,
    n_rows: int = 48,
) -> dict:
    """Empirical fractions of whole-library studies with P <= 5 and P <= 10.

    Draws ``n`` studies with :func:`sample_library_study` (padding policy included) on seeds
    ``seed .. seed + n - 1`` with ``n_rows`` rows each (P does not depend on the row count).
    Returns ``p_le_5``, ``p_le_10``, the targets, ``n``, P quantiles, and the fraction of
    draws per source.
    """
    ps = np.empty(int(n), dtype=np.int64)
    sources: dict[str, int] = {}
    for i in range(int(n)):
        st = sample_library_study(
            int(seed) + i, int(n_rows), library=library, prior=prior
        )
        ps[i] = st["X"].shape[1]
        src = str(st["meta"].get("source"))
        sources[src] = sources.get(src, 0) + 1
    return {
        "n": int(n),
        "p_le_5": float(np.mean(ps <= 5)),
        "p_le_10": float(np.mean(ps <= 10)),
        "targets": {} if isinstance(library, UnifiedPrior) else dict(library.small_p),
        "p_quantiles": {
            f"p{q}": float(np.percentile(ps, q)) for q in (5, 10, 25, 50, 75, 90, 95)
        },
        "source_fractions": {k: v / float(n) for k, v in sorted(sources.items())},
    }


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    from . import historical_programs

    return getattr(historical_programs, name)
