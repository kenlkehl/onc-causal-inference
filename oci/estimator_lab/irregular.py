"""Learn anonymous trajectories for asynchronous scalar measurements.

Each series key identifies a repeated measurement. No name is interpreted,
no response enters the fit, and each channel has its own observation clock.
"""

from collections import Counter
from dataclasses import dataclass

import numpy as np


def _clean(record):
    if record is None:
        return {}
    if not isinstance(record, dict):
        raise TypeError("expected series mapping names to [day, value] observations")
    out = {}
    for key, raw in record.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("each series requires a stable nonempty key")
        if not isinstance(raw, (tuple, list, np.ndarray)):
            raise TypeError("expected a sequence of measurements")
        if len(raw) == 0:
            continue
        values = np.asarray(raw)
        if values.ndim != 2 or values.shape[1] != 2 or values.dtype.kind not in "fiu":
            raise ValueError("expected numeric [day, value] pairs")
        x = values.astype(float)
        if not np.isfinite(x).all() or np.any(x[:, 0] > 0):
            raise ValueError("measurements must be finite and pretreatment")
        # A repeated value on one day must not count as multiple visits.
        x = x[np.lexsort((x[:, 1], x[:, 0]))]
        days, first, count = np.unique(x[:, 0], return_index=True, return_counts=True)
        u = np.add.reduceat(x[:, 1], first) / count
        out[key] = (days, u)
    return out


def _make(rows, key, cuts):
    time = np.full((len(rows), len(cuts) + 1), np.nan)
    # Fixed summaries cover isolated extremes, the last value and observation.
    summary = np.full((len(rows), 6), np.nan)
    summary[:, 0] = 0.0
    for i, row in enumerate(rows):
        if key not in row:
            continue
        t, value = row[key]
        j = np.searchsorted(cuts, t)
        k, idx, size = np.unique(j, return_index=True, return_counts=True)
        time[i, k] = np.add.reduceat(value, idx) / size
        summary[i] = (
            len(t),
            -t[-1],
            value[-1],
            value.min(),
            value.max(),
            value[-1] - value[0] if len(t) > 1 else np.nan,
        )
    return time, summary


def _groups(x):
    mask = np.isfinite(x)
    code = mask @ (1 << np.arange(x.shape[1]))
    for pattern in np.unique(code):
        if pattern == 0:
            continue
        idx = np.flatnonzero(code == pattern)
        good = mask[idx[0]]
        yield idx, good


def _complete(x, groups, mean, cov, *, moments=False):
    # Conditional mean and the sum of conditional covariance matrices.
    full = x.copy()
    uncertainty = np.zeros_like(cov)
    for rows, good in groups:
        miss = ~good
        if miss.any():
            slope = np.linalg.solve(cov[np.ix_(good, good)], cov[np.ix_(good, miss)])
            full[np.ix_(rows, miss)] = mean[miss] + (x[np.ix_(rows, good)] - mean[good]) @ slope
            if moments:
                uncertainty[np.ix_(miss, miss)] += len(rows) * (
                    cov[np.ix_(miss, miss)] - cov[np.ix_(miss, good)] @ slope
                )
    return full, uncertainty


def _fit(time):
    x = time[np.isfinite(time).any(axis=1)]
    mean = np.nanmean(x, axis=0)
    scale = np.nanvar(x, axis=0).mean()
    cov = np.diag(np.nanvar(x, axis=0) + 0.01 * scale)
    if not np.isfinite(scale) or scale <= 0:
        return mean, cov, np.empty((x.shape[1], 0))
    groups = list(_groups(x))
    for _ in range(12):
        full, uncertainty = _complete(x, groups, mean, cov, moments=True)
        mean = full.mean(0)
        d = full - mean
        new = (d.T @ d + uncertainty) / len(full)
        cov = 0.98 * (new + new.T) * 0.5 + 0.02 * scale * np.eye(len(mean))
    values, axes = np.linalg.eigh(cov)
    keep = np.flatnonzero(values > 0.03 * values.max())[-3:][::-1]
    axes = axes[:, keep]
    pivots = np.abs(axes).argmax(0)
    axes *= np.sign(axes[pivots, np.arange(len(keep))])
    return mean, cov, axes


@dataclass(frozen=True)
class Channel:
    key: str
    cuts: np.ndarray
    mean: np.ndarray
    covariance: np.ndarray
    axes: np.ndarray

    @classmethod
    def fit(cls, rows, key):
        # Keep bins with support by splitting only between observed dates.
        dates = np.concatenate([r[key][0] for r in rows if key in r])
        cuts = np.unique(np.quantile(dates, np.arange(1, 6) / 6, method="lower"))
        cuts = cuts[cuts < dates.max()]
        time, summary = _make(rows, key, cuts)
        model = cls(key, cuts, *_fit(time))
        return model, model.features(time, summary)

    def features(self, time, summary):
        full, _ = _complete(time, list(_groups(time)), self.mean, self.covariance)
        return np.column_stack((summary, (full - self.mean) @ self.axes))

    def _read_clean(self, rows):
        return self.features(*_make(rows, self.key, self.cuts))


@dataclass(frozen=True)
class Irregular:
    channels: tuple[Channel, ...]
    keep: np.ndarray

    @classmethod
    def fit(cls, context, *, limit=24):
        if not isinstance(limit, int) or not 1 <= limit <= 64:
            raise ValueError("expected 1 to 64 channels")
        rows = [_clean(v) for v in context]
        count = Counter(name for row in rows for name in row)
        names = sorted((k for k, n in count.items() if n >= 8), key=lambda k: (-count[k], k))[
            :limit
        ]
        if not names:
            raise ValueError("series need a measurement in at least eight context patients")
        fitted, left = zip(*(Channel.fit(rows, key) for key in names), strict=True)
        features = np.column_stack(left)
        valid = np.isfinite(features)
        # Avoid constant and duplicate summaries, e.g. last/min/max for
        # series recorded only once. Never inspect query values for this.
        selected = []
        seen = set()
        for j in range(features.shape[1]):
            present = valid[:, j]
            if present.sum() < 4:
                continue
            column = features[present, j]
            if present.all() and column.max() == column.min():
                continue
            tag = (present.tobytes(), column.tobytes())
            if tag not in seen:
                seen.add(tag)
                selected.append(j)
        if not selected:
            raise ValueError("no variable series measurements")
        keep = np.asarray(selected, dtype=int)
        return cls(fitted, keep), features[:, keep]

    def read(self, query):
        rows = [_clean(v) for v in query]
        return np.column_stack([c._read_clean(rows) for c in self.channels])[:, self.keep]
