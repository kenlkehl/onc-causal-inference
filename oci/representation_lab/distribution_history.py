"""Learn a low-dimensional summary of the joint distribution of time and value.

Each channel is independent. Only context patients estimate value and time
ranks, covariances and directions. Day resolution and eligibility are fixed
to match the random-coefficient and principal component readers.
"""

from dataclasses import dataclass

import numpy as np

from oci.trajectory_learning.observations import Records

from . import irregular_basis, random_curves


def percentile(x, reference):
    """Context empirical midrank. New values may lie beyond all past ones."""
    v = np.sort(reference)
    return (np.searchsorted(v, x) + np.searchsorted(v, x, side="right")) / (
        2.0 * len(v)
    )


def encode(days, values, fitted):
    # Products of cosine basis functions on the unit square. No pure
    # time terms. Smoothness penalty limits the influence of rapid changes.
    u = percentile(days, days[fitted])
    v = percentile(values, values[fitted])
    k = np.arange(5)
    ell = np.arange(1, 5)
    t = np.sqrt(2.0) * np.cos(np.pi * u[:, None] * k)
    t[:, 0] = 1.0
    y = np.sqrt(2.0) * np.cos(np.pi * v[:, None] * ell)
    pairs = t[:, :, None] * y[:, None, :] / np.hypot(k[:, None], ell)
    return pairs.reshape(len(days), -1)


@dataclass(frozen=True)
class Components:
    mean: np.ndarray
    within: np.ndarray
    between: np.ndarray
    ridge: float

    @classmethod
    def fit(cls, features, counts):
        """Fit covariance of patient means minus visit-level noise."""
        if (
            features.ndim != 2
            or counts.ndim != 1
            or len(features) != counts.sum()
            or (
                counts.dtype.kind not in "iu"
                or len(counts) < 2
                or counts.min() < 1
                or counts.max() < 2
                or features.shape[1] < 1
                or not np.isfinite(features).all()
            )
        ):
            raise ValueError("need complete blocks with repeated readings")
        start = np.r_[0, np.cumsum(counts[:-1], dtype=np.int64)]
        means = np.add.reduceat(features, start, axis=0) / counts[:, None]
        residual = features - np.repeat(means, counts.astype(np.int64), axis=0)
        within = residual.T @ residual / (len(features) - len(counts))
        mean = means.mean(0)
        total = (means - mean).T @ (means - mean) / (len(counts) - 1)
        raw = total - np.mean(1.0 / counts) * within
        eig, space = np.linalg.eigh(raw)
        between = (space * eig.clip(min=0.0)) @ space.T
        ridge = 1.0e-4 * max(float(np.trace(total + within)) / len(mean), 1.0e-10)
        return cls(mean, within, between, ridge)

    def reduce_noise(self, values, counts):
        """Best linear estimate under the working covariance model, centered."""
        if (
            values.shape != (len(counts), len(self.mean))
            or counts.ndim != 1
            or counts.dtype.kind not in "iu"
            or np.any(counts < 1)
            or not np.isfinite(values).all()
        ):
            raise ValueError("one mean per recorded person")
        # One solve per distinct count, including counts seen only at prediction.
        out = np.empty_like(values, dtype=float)
        regular = self.between + self.ridge * np.eye(len(self.mean))
        for m in np.unique(counts):
            keep = counts == m
            transform = np.linalg.solve(regular + self.within / m, self.between)
            out[keep] = (values[keep] - self.mean) @ transform
        return out


def compress(x, fitted, rank=3):
    if not 1 <= rank <= x.shape[1] or not np.any(fitted):
        raise ValueError("invalid dimension or no context")
    center = x[fitted].mean(0)
    fit = x[fitted] - center
    eigen, w = np.linalg.eigh(fit.T @ fit)
    axis = w[:, -rank:][:, ::-1].copy()
    idx = np.arange(rank)
    axis *= np.sign(axis[np.argmax(np.abs(axis), axis=0), idx])
    axis[:, eigen[-rank:][::-1] < 1.0e-10 * max(1.0, eigen[-1])] = 0.0
    return (x - center) @ axis


def channel(rows, days, values, n):
    """One reading per person per date, sorted by row then time."""
    if (
        rows.ndim != 1
        or rows.shape != days.shape
        or rows.shape != values.shape
        or rows.dtype.kind not in "iu"
        or not len(rows)
        or rows[0] < 0
        or (rows[1:] < rows[:-1]).any()
        or (days > 0).any()
        or ((rows[1:] == rows[:-1]) & (days[1:] <= days[:-1])).any()
        or not np.isfinite([days, values]).all()
    ):
        raise ValueError("invalid visit order or values")
    first = np.r_[0, 1 + np.flatnonzero(rows[1:] != rows[:-1])]
    count = np.diff(np.r_[first, len(rows)])
    idx = rows[first]
    visits = rows < n
    trained = idx < n
    if trained.sum() < 2 or count[trained].max() < 2:
        raise ValueError("not enough repeated observations")
    features = encode(days, values, visits)
    fit = Components.fit(features[visits], count[trained])
    mu = np.add.reduceat(features, first, axis=0) / count[:, None]
    shrunk = fit.reduce_noise(mu, count)
    center, scale = irregular_basis._scale(values[visits])
    if scale <= 0:
        raise ValueError("constant measurement")
    # Hold short-scale volatility fixed across both estimates and the grid reader.
    z = ((values.astype(float) - center) / scale).clip(-6.0, 6.0)
    delta = np.r_[0.0, np.diff(z)]
    delta[first] = 0.0
    scatter = np.sqrt(np.add.reduceat(delta**2, first) / np.maximum(count - 1, 1))
    scatter[count < 2] = np.nan
    result = [
        np.column_stack((compress(x, trained), np.arcsinh(scatter)))
        for x in (mu, shrunk)
    ]
    return idx, *result


def features(obs: Records, n: int, schema, confidence=None):
    """Use the same preselected context-only type list as the other methods."""
    if not (2 <= n <= obs.n and len(schema) and len(schema) == len(set(schema))):
        raise ValueError("need a context sample and a distinct channel list")
    data = random_curves.by_day(obs, confidence)
    lookup = {k: i for i, k in enumerate(data.keys)}
    ptr = np.searchsorted(data.channel, np.arange(len(lookup) + 1))
    out = np.full((2, obs.n, len(schema), 4), np.nan)
    for j, key in enumerate(schema):
        if key not in lookup:
            raise ValueError("missing measurement channel")
        k = lookup[key]
        h = slice(ptr[k], ptr[k + 1])
        idx, raw, clean = channel(data.row[h], data.day[h], data.value[h], n)
        out[0, idx, j] = raw
        out[1, idx, j] = clean
    return out[0].reshape(obs.n, -1), out[1].reshape(obs.n, -1)
