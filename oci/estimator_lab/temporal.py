"""Learn anonymous coordinates from within-patient changes over time.

Use a common embedding space across repeated observations. A patient
contributes equal total weight to the two second-moment estimates. There
is no access to treatment or response. The eigenvalues describe
persistence over *observed* adjacent intervals.
"""

from dataclasses import dataclass

import numpy as np


def trace(record, dimension=None):
    if record is None:
        return None
    if not isinstance(record, dict) or set(record) != {"days", "values"}:
        raise ValueError("expected a record with dates and vectors")
    days = np.asarray(record["days"], dtype=float)
    obs = np.asarray(record["values"], dtype=float)
    if days.ndim != 1 or len(days) == 0 or np.max(days) > 0 or not np.isfinite(days).all():
        raise ValueError("expected a list of pretreatment times")
    if obs.ndim != 2 or len(obs) != len(days) or not obs.shape[1] or not np.isfinite(obs).all():
        raise ValueError("one finite embedding per date is required")
    if dimension is not None and obs.shape[1] != dimension:
        raise ValueError("all observations must use the same embedding")
    order = days.argsort(kind="stable")
    group, start, count = np.unique(days[order], return_index=True, return_counts=True)
    return group, np.add.reduceat(obs[order], start, axis=0) / count[:, None]


def factors(first, last, weight):
    """Whiten the two endpoints together and diagonalize the cross-moment."""
    if len(first) != len(last) or len(first) != len(weight) or len(first) < 2:
        raise ValueError("need aligned pairs")
    first, last = np.asarray(first, dtype=float), np.asarray(last, dtype=float)
    if (
        first.ndim != 2
        or first.shape != last.shape
        or not first.shape[1]
        or not np.isfinite(first).all()
        or not np.isfinite(last).all()
    ):
        raise ValueError("expected two arrays of finite observations")
    w = np.asarray(weight, dtype=float)
    if w.ndim != 1 or w.min() <= 0 or not np.isfinite(w).all():
        raise ValueError("invalid pair weights")
    w = w / w.sum()
    center = 0.5 * ((w @ first) + (w @ last))
    scale = np.sqrt(0.5 * w)[:, None]
    x = (first - center) * scale
    y = (last - center) * scale
    v, u = np.linalg.eigh(x.T @ x + y.T @ y)
    keep = v > np.maximum(1.0e-12, v.max() * 1.0e-6)
    if not keep.any():
        raise ValueError("no detectable variation")
    h = u[:, keep] / np.sqrt(v[keep])
    e = (x @ h).T @ (y @ h)
    spectrum, basis = np.linalg.eigh(e + e.T)
    axes = h @ basis[:, ::-1]
    pivot = np.abs(axes).argmax(axis=0)
    axes *= np.sign(axes[pivot, np.arange(len(pivot))])
    return center, axes, spectrum[::-1]


@dataclass(frozen=True)
class Trajectory:
    center: np.ndarray
    transform: np.ndarray
    persistence: np.ndarray

    @classmethod
    def fit(cls, context):
        left = []
        right = []
        weights = []
        width = None
        for row in context:
            item = trace(row, width)
            if item is not None:
                days, x = item
                width = x.shape[1]
                if len(days) > 1:
                    left.append(x[:-1])
                    right.append(x[1:])
                    weights.append(np.full(len(days) - 1, 1.0 / (len(days) - 1)))
        if len(weights) < 2:
            raise ValueError("need repeated observations for multiple patients")
        return cls(*factors(np.vstack(left), np.vstack(right), np.concatenate(weights)))

    def read(self, records, *, summaries=("last",)):
        if (
            not summaries
            or len(set(summaries)) != len(summaries)
            or not set(summaries) <= {"last", "mean", "change"}
        ):
            raise ValueError("invalid temporal summaries")
        out = np.full((len(records), len(summaries) * len(self.persistence)), np.nan)
        for i, row in enumerate(records):
            item = trace(row, len(self.center))
            if item is None:
                continue
            day, x = item
            z = (x - self.center) @ self.transform
            diff = z[-1] - z[0] if len(day) > 1 else np.full(z.shape[1], np.nan)
            values = {"last": z[-1], "mean": z.mean(0), "change": diff}
            out[i] = np.concatenate([values[k] for k in summaries])
        return out
