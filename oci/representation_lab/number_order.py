"""Interventions on the explicit values alone in a frozen clinical text reader.

These are diagnostics on learned mention classes. Changing a feature of the
reader is not an intervention on a patient's physiological state.
"""

import numpy as np

OPTIONS = ("reverse", "flat", "relative")


def changed(observations, study, *, min_support=20):
    """Work within patient and inferred measurement, in original token order."""
    r = observations
    if (
        study.shape != (r.n,)
        or study.dtype != bool
        or not study.any()
        or min_support <= 0
    ):
        raise ValueError("expected context sample indicator and positive support")
    key = r.row.astype(np.int64) * len(r.keys) + r.channel
    ids, groups, size = np.unique(key, return_inverse=True, return_counts=True)
    groups = groups.ravel()
    # Input mentions with the same date are sorted by their initial position.
    order = np.lexsort((np.arange(len(key)), r.day, groups))
    when = r.day[order]
    start = np.cumsum(size) - size
    multi = when[start] != when[start + size - 1]
    values = r.value.astype(float)
    # Reverse only across classes with multiple visit dates. This is a
    # permutation, so means, variances, counts and observed ranges agree.
    first = start[groups[order]]
    mirror = order[2 * first + size[groups[order]] - np.arange(len(key)) - 1]
    reverse = values.copy()
    eligible = multi[groups[order]]
    reverse[order[eligible]] = values[mirror[eligible]]
    # The levels still reflect the frequency of each recorded amount.
    average = np.bincount(groups, weights=values, minlength=len(size)) / size
    flat = np.where(multi[groups], average[groups], values)
    # For strictly positive sequences, preserve *ratios*, while changing the
    # patient-specific center to a common, training-only value for the channel.
    positive = np.bincount(groups, weights=values <= 0, minlength=len(size)) == 0
    logs = np.log(np.where(values > 0, values, 1.0))
    center = np.bincount(groups, weights=logs, minlength=len(size)) / size
    row, kind = divmod(ids, len(r.keys))
    ref = positive & study[row]
    counts = np.bincount(kind[ref], minlength=len(r.keys))
    means = np.bincount(
        kind[ref], weights=center[ref], minlength=len(r.keys)
    ) / np.maximum(counts, 1)
    chosen = (positive & (counts[kind] >= min_support))[groups]
    relative = values.copy()
    relative[chosen] = np.exp(
        logs[chosen] - center[groups[chosen]] + means[r.channel[chosen]]
    )
    changes = {"reverse": reverse, "flat": flat, "relative": relative}
    if any(not np.isfinite(x).all() for x in changes.values()):
        raise ValueError("nonfinite perturbation")
    return changes, {
        "classes": len(ids),
        "multiday": int(multi.sum()),
        "tagged": len(key),
        "positive_adjusted": int(chosen.sum()),
        "channels_adjusted": int((counts >= min_support).sum()),
    }


def interventions(amounts, tagged, study):
    """The recognizer chooses the edited positions without using the values."""
    ix = tagged.index
    obs = tagged.records
    if (
        amounts.ndim != 1
        or amounts.dtype.kind != "f"
        or not np.isfinite(amounts).all()
        or ix.shape != obs.value.shape
        or ix.dtype.kind not in "iu"
        or (ix < 0).any()
        or (ix >= len(amounts)).any()
        or (ix[1:] <= ix[:-1]).any()
        or not np.array_equal(amounts[ix], obs.value)
    ):
        raise ValueError("inconsistent positions")
    updates, meta = changed(obs, study)
    out = {}
    for k, v in updates.items():
        x = amounts.copy()
        x[ix] = v
        if not np.isfinite(x).all():
            raise ValueError("amounts overflow after change of scale")
        out[k] = x
        meta[k] = int(np.count_nonzero(x != amounts))
    meta["mentions"] = len(amounts)
    return out, meta
