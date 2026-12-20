"""Learn measurement identities from noisy historical text-record coincidences.

A prediction input is a masked language state. Clinical features, outcomes, days,
amounts and paired observations are absent from the classifier at application.
"""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from oci.trajectory_learning.observations import Records

from .pairing import mentions

METHODS = ("exact", "window", "excess", "sparse")


def objective(scores, hit, background):
    """A centered Brier loss, summed over all non-null candidates."""
    if (
        scores.ndim != 2
        or scores.shape != hit.shape
        or scores.shape != background.shape
    ):
        raise ValueError("expected aligned probability and coincidence matrices")
    return ((1 - background) * scores.square() - 2 * (hit - background) * scores).sum(1)


@dataclass(frozen=True)
class Window:
    days: float = 7.0
    tolerance: float = 0.02

    def __post_init__(self):
        if (
            not np.isfinite(self.days)
            or not np.isfinite(self.tolerance)
            or self.days < 0
            or not 0 <= self.tolerance < 1
        ):
            raise ValueError("invalid match window")


def cdf(records, mask, keys):
    """Within-cohort empirical distribution. Include training patients only."""
    if mask.shape != (records.n,) or mask.dtype != np.bool_:
        raise ValueError("study mask does not align")
    chosen = mask[records.row]
    ix = {k: i for i, k in enumerate(records.keys)}
    return tuple(
        np.sort(records.value[chosen & (records.channel == ix[k])].astype(float))
        if k in ix
        else np.empty(0, float)
        for k in keys
    )


def probability(values, lo, hi, count):
    """Chance of at least one independent replacement within the amount window."""
    if not len(values):
        # No historical support in this group for estimating a correction.
        return np.zeros_like(lo, dtype=float)
    first, last = np.searchsorted(values, lo), np.searchsorted(values, hi, side="right")
    return 1.0 - (1.0 - (last - first) / len(values)) ** count


def aligned(row, day, value, records: Records, keys, distributions, window):
    """Coincidences within person. Row indices already refer to the same patients."""
    size = len(row)
    if (
        row.shape != (size,)
        or day.shape != (size,)
        or value.shape != (size,)
        or row.dtype.kind not in "iu"
        or (row < 0).any()
        or (row >= records.n).any()
        or not np.isfinite(day).all()
        or (day > 0).any()
        or not np.isfinite(value).all()
        or len(keys) != len(distributions)
        or len(set(keys)) != len(keys)
    ):
        raise ValueError("misaligned mentions or channels")
    days = day.astype(float)
    values = value.astype(float)
    # The floor defines a tolerance for measurements close to zero.
    width = window.tolerance * np.maximum(1.0, np.abs(values))
    lo, hi = values - width, values + width
    hit = np.zeros((size, len(keys)), np.uint8)
    chance = np.zeros((size, len(keys)), np.float32)
    exact = np.zeros_like(hit)
    if not len(row) or not len(keys):
        return exact, hit, chance
    code = {k: i for i, k in enumerate(keys)}
    kind = np.asarray([code.get(k, -1) for k in records.keys], dtype=np.int32)[
        records.channel
    ]
    order = np.lexsort((records.day, records.row))
    order = order[kind[order] >= 0]
    # Binary search within person. Only candidate readings for same-day or
    # nearby mentions are expanded. Patient IDs need not arrive in sorted order.
    bounds = np.searchsorted(records.row[order], np.arange(records.n + 1))
    who = np.argsort(row, kind="stable")
    split = np.r_[0, 1 + np.flatnonzero(np.diff(row[who])), size]
    lhs = np.empty(size, np.int64)
    rhs = np.empty(size, np.int64)
    for start, end in pairwise(split):
        ix = who[start:end]
        person = row[ix[0]]
        base, end_at = bounds[person : person + 2]
        t = records.day[order[base:end_at]]
        lhs[ix] = base + np.searchsorted(t, days[ix] - window.days)
        rhs[ix] = base + np.searchsorted(t, days[ix] + window.days, side="right")
    counts = rhs - lhs
    if not counts.any():
        return exact, hit, chance
    mention = np.repeat(np.arange(size), counts)
    pos = np.arange(len(mention)) + (lhs - counts.cumsum() + counts)[mention]
    item = order[pos]
    column = kind[item]
    reading = records.value[item]
    use = (lo[mention] <= reading) & (reading <= hi[mention])
    hit[mention[use], column[use]] = 1
    same = (values[mention] == reading) & (days[mention] == records.day[item])
    exact[mention[same], column[same]] = 1
    hist = np.bincount(mention * len(keys) + column, minlength=hit.size).reshape(
        hit.shape
    )
    for k, amounts in enumerate(distributions):
        ix = np.flatnonzero(hist[:, k])
        if len(ix):
            chance[ix, k] = probability(amounts, lo[ix], hi[ix], hist[ix, k])
    return exact, hit, chance


def paired(store, records, patients, keys, distributions, window):
    """Look up the patient map explicitly. Patient order in an archive may vary."""
    order = np.argsort(patients)
    if len(patients) != records.n or np.any(np.diff(patients[order]) == 0):
        raise ValueError("patients repeated or incomplete")
    ix = np.searchsorted(patients[order], store.rows)
    if np.any(ix >= len(patients)) or not np.array_equal(
        patients[order[ix]], store.rows
    ):
        raise ValueError("unmatched historical patient")
    row, day, amount = mentions(store)
    return aligned(order[ix][row], day, amount, records, keys, distributions, window)
