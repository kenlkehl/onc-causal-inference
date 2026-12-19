"""Construct unlabeled clinical learning tasks from pre-index event streams.

Keys connect the same recorded measurement across sites. They are never
parsed for meaning or passed to the neural network. Preprocessing uses only
auxiliary training rows, with validation rows scored under that transform.
"""

from dataclasses import dataclass

import numpy as np

from oci.trajectory_learning.panel import Scale

SUMMARIES = ("frequency", "recency", "level", "change", "dispersion", "span", "latest")


def summarize(records, scale):
    row, channel, value = scale.prepare(records)
    p = len(scale.keys)
    size = p * records.n
    key = row.astype(np.int64) * p + channel

    def total(x=None):
        return np.bincount(key, weights=x, minlength=size).astype(float)

    visits = total()
    raw = value[:, 0].astype(float)
    t = -value[:, 1].astype(float)
    average = total(raw) / np.maximum(1.0, visits)
    mean_day = total(t) / np.maximum(1.0, visits)
    v = raw - average[key]
    u = t - mean_day[key]
    change = total(v * u) / (total(u**2) + 0.1)
    sd = np.sqrt(total(v**2) / np.maximum(1.0, visits - 1))
    first = np.full(size, np.inf)
    last = -first
    np.minimum.at(first, key, t)
    np.maximum.at(last, key, t)
    final = t == last[key]
    latest = total(raw * final) / np.maximum(1.0, total(final))
    span = last - first
    for x in (last, average, latest):
        x[visits == 0] = np.nan
    for x in (sd, span, change):
        x[visits < 2] = np.nan
    out = (np.log1p(visits), last, average, change, sd, span, latest)
    return np.concatenate(
        [a.reshape(records.n, p).astype(np.float32) for a in out], axis=1
    )


def cadence(ptr, days):
    """A date-only regression control for the co-occurrence of two records."""
    n = len(ptr) - 1
    if (
        n < 1
        or ptr.shape != (n + 1,)
        or ptr.dtype.kind not in "iu"
        or ptr[0] != 0
        or ptr[-1] != len(days)
        or np.any(ptr[1:] < ptr[:-1])
        or days.ndim != 1
        or not np.isfinite(days).all()
        or np.any(days > 0)
    ):
        raise ValueError("need pretreatment note dates")
    t = np.log1p(-days.astype(float))
    i = np.repeat(np.arange(n), np.diff(ptr))
    edges = np.linspace(0.0, np.log1p(1825), 17)
    bucket = np.clip(np.searchsorted(edges, t) - 1, 0, 15)
    count = np.bincount(i * 16 + bucket, minlength=n * 16).reshape(n, 16)
    avg = np.bincount(i, weights=t, minlength=n) / np.maximum(1, np.diff(ptr))
    var = np.bincount(i, weights=(t - avg[i]) ** 2, minlength=n) / np.maximum(
        1, np.diff(ptr)
    )
    return np.column_stack(
        [np.log1p(count), np.sqrt(count), np.log1p(np.diff(ptr)), avg, var]
    )


def independent(matrix, rows, count, tol=0.015):
    """Pivot on residual variance. Tied events use the original order."""
    if count < 1 or rows.ndim != 1 or len(rows) < 3 or not np.isfinite(matrix).all():
        raise ValueError("need a finite training panel")
    a = matrix[rows].astype(float)
    g = (a.T @ a) / len(a)
    selected = []
    for _ in range(count):
        j = int(np.argmax(np.diag(g)))
        if g[j, j] < tol:
            break
        selected.append(j)
        v = g[:, j] / np.sqrt(g[j, j])
        g -= np.outer(v, v)
    return np.asarray(selected, int)


@dataclass
class Target:
    tasks: tuple
    data: np.ndarray
    explained: np.ndarray


def build(records, clocks, train, *, min_people=250, count=128, remove_dates=True):
    """Teach recovery beyond the shared visit schedule."""
    if len(records) != len(clocks) or len(records) < 1:
        raise ValueError("one calendar per population required")
    n = sum(q.n for q in records)
    if (
        len(np.unique(train)) != len(train)
        or len(train) < 3
        or np.min(train) < 0
        or np.max(train) >= n
    ):
        raise ValueError("invalid training membership")
    mask = np.zeros(n, bool)
    mask[train] = True
    masks = np.split(mask, np.cumsum([q.n for q in records])[:-1])
    scale = Scale.fit(records, masks, min_people=min_people)
    if min(np.sum(m) for m in masks) < 2:
        raise ValueError("insufficient training membership")
    targets = []
    for data, clock, keep in zip(records, clocks, masks, strict=True):
        if len(clock) != data.n:
            raise ValueError("unpaired histories")
        z = summarize(data, scale)
        center = np.nansum(z[keep], 0, dtype=float) / np.maximum(
            1.0, np.isfinite(z[keep]).sum(0)
        )
        x = np.nan_to_num(z - center, nan=0.0)
        if remove_dates:
            b = clock - clock[keep].mean(0)
            b = b / np.maximum(1.0e-5, b[keep].std(0))
            gram = b[keep].T @ b[keep] + 0.005 * keep.sum() * np.eye(b.shape[1])
            x -= b @ np.linalg.solve(gram, b[keep].T @ x[keep])
        targets.append(x.astype(np.float32))
    y = np.vstack(targets)
    var = y[train].var(0, dtype=float)
    y /= np.maximum(np.sqrt(var), 0.035)
    y = np.clip(y, -5.0, 5.0)
    index = independent(y, train, count)
    if len(index) < 1:
        raise ValueError("no nonconstant targets")
    tags = [(k, s) for s in SUMMARIES for k in scale.keys]
    return Target(
        tuple(tags[j] for j in index),
        y[:, index].copy(),
        np.var(y[train][:, index], axis=0, dtype=float),
    )
