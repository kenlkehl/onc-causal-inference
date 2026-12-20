"""Sensitivity of study-specific text features to deleting a single person.

Only the local, rotated coordinates are eligible for screening. Never
filter user-supplied covariates or the shared amount and language readers.
"""

from dataclasses import dataclass, replace
from math import isqrt

import numpy as np

MAX_LOSS = 0.25
OPTIONS = ("original", "guarded", "compact", "shared")


def rank_limit(requested, n):
    if requested < 1 or n < 1:
        raise ValueError("positive rank and sample count required")
    return min(requested, isqrt(n))


def concentration(x):
    """Fraction of centered sum of squares lost on removing the most influential row.

    Treat a constant or undefined direction as unsupported. Missing entries
    do not contribute information about the orientation of the feature.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not len(x) or np.isinf(x).any():
        raise ValueError("expected finite or missing local features")
    observed = np.isfinite(x)
    n = observed.sum(0)
    first = x[np.argmax(observed, axis=0), np.arange(x.shape[1])]
    shifted = np.where(observed, x - first, 0.0)
    # Subtract a fixed entry before averaging to preserve exact constants.
    # Normalize before fourth moments to handle very small measurement units.
    scale = np.max(np.abs(shifted), axis=0)
    shifted /= np.where(scale > 0.0, scale, 1.0)
    center = shifted.sum(0) / np.maximum(n, 1)
    d = np.where(observed, shifted - center, 0.0)
    energy = d * d
    total = energy.sum(0)
    peak = np.divide(energy.max(0), total, out=np.ones_like(total), where=total > 0.0)
    support = np.divide(
        total**2, (energy * energy).sum(0), out=np.zeros_like(total), where=total > 0.0
    )
    ratio = peak * n / np.maximum(n - 1, 1)
    return np.where(total > 0.0, np.minimum(1.0, ratio), 1.0), support


def select(x, method):
    if method not in OPTIONS:
        raise ValueError("unknown local support option")
    peak, _ = concentration(x)
    if method == "shared":
        return np.zeros(len(peak), bool)
    if method == "original":
        return np.ones(len(peak), bool)
    return peak < MAX_LOSS


def screen(context, query, info, method):
    shared = info["shared_columns"]
    width = info["local_columns"]
    if (
        shared <= 0
        or width < 0
        or context.ndim != 2
        or query.ndim != 2
        or context.shape[1] != query.shape[1]
        or shared + width > context.shape[1]
    ):
        raise ValueError("misaligned local block")
    idx = slice(shared, shared + width)
    local = context[:, idx]
    keep = select(local, method)
    include = np.ones(context.shape[1], bool)
    include[idx] = keep
    new_info = dict(info)
    peak, support = concentration(local)
    new_info["local_columns"] = int(keep.sum())
    new_info["local_support"] = {
        "method": method,
        "input_columns": width,
        "removed": int((~keep).sum()),
        "limit": MAX_LOSS if method in ("guarded", "compact") else None,
        "largest_deletion_fraction": float(peak.max()) if width else None,
        "median_support": float(np.median(support)) if width else None,
    }
    if width and not keep.any():
        new_info["local_status"] = (
            "disabled" if method == "shared" else "insufficient_support"
        )
    if keep.all():
        return context, query, new_info
    return context[:, include], query[:, include], new_info


@dataclass(frozen=True)
class CheckedReader:
    """Adapter for a learned history reader joined to the amount reader."""

    reader: object
    method: str

    def read(self, context, query):
        current = self.reader
        if self.method == "compact":
            from oci.estimator_lab.api import _present

            h = current.history
            n = max(1, min(h.max_adaptation, int(_present(context).size)))
            current = replace(current, history=replace(h, rank=rank_limit(h.rank, n)))
        c, q, info = current.read(context, query)
        return screen(c, q, info, self.method)


def attach(estimator, method):
    from .number_inference import JoinedReader

    if method not in OPTIONS or not isinstance(estimator.reader, JoinedReader):
        raise ValueError("use once on a joined history reader")
    return replace(estimator, reader=CheckedReader(estimator.reader, method))
