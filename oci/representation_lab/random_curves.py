"""Estimate a small random-coefficient model for each anonymous measurement.

Fit entirely on a context cohort, with arbitrary schedules and optional
measurement-type confidence. Neither selection nor fitting uses any outcomes.
"""

from dataclasses import dataclass

import numpy as np

from oci.trajectory_learning.observations import Records


def by_day(obs: Records, confidence=None):
    """One vote per observed patient, channel and time.

    Average tied readings with the highest confidence. Resolve ties in a
    deterministic order, including in floating point.
    """
    if confidence is None:
        confidence = np.ones(len(obs.row))
    confidence = np.asarray(confidence, float)
    if (
        confidence.shape != obs.row.shape
        or not np.isfinite(confidence).all()
        or (confidence < 0).any()
        or (confidence > 1).any()
    ):
        raise ValueError("expected one probability per reading")
    order = np.lexsort((obs.value, -confidence, obs.day, obs.row, obs.channel))
    if not len(order):
        return obs
    c, r, t, y, s = (
        field[order] for field in (obs.channel, obs.row, obs.day, obs.value, confidence)
    )
    first = np.r_[
        0, 1 + np.flatnonzero((c[1:] != c[:-1]) | (r[1:] != r[:-1]) | (t[1:] != t[:-1]))
    ]
    highest = s == np.repeat(s[first], np.diff(np.r_[first, len(c)]))
    values = np.add.reduceat(highest * y.astype(float), first) / np.add.reduceat(
        highest.astype(int), first
    )
    return Records(obs.n, obs.keys, r[first], c[first], t[first], values)


def moments(row, design, value, n):
    """X'X, X'y and y'y, including zero blocks for patients with no tests."""
    x = np.column_stack([design, value])
    stride = x.shape[1]
    out = np.empty((n, stride, stride))
    for a in range(stride):
        for b in range(a + 1):
            out[:, a, b] = out[:, b, a] = np.bincount(
                row, weights=x[:, a] * x[:, b], minlength=n
            )
    return out[:, :-1, :-1], out[:, :-1, -1], out[:, -1, -1]


def posterior(gram, rhs, total, mu, cov, variance):
    precision = np.linalg.inv(cov)
    post_cov = np.linalg.inv(gram / variance + precision)
    post_mu = (post_cov @ (rhs / variance + precision @ mu)[..., None])[..., 0]
    expected = (
        total
        - 2 * np.sum(post_mu * rhs, 1)
        + np.einsum(
            "ijk,ijk->i", gram, post_cov + post_mu[:, :, None] * post_mu[:, None, :]
        )
    )
    return post_mu, post_cov, expected.clip(min=0.0)


@dataclass(frozen=True)
class Curve:
    """With three coefficients a curve can reverse direction once."""

    grid: np.ndarray
    center: float
    scale: float
    mean: np.ndarray
    covariance: np.ndarray
    variance: float

    def moments(self, row, t, y, n):
        rank = (
            np.searchsorted(self.grid, t, "left")
            + np.searchsorted(self.grid, t, "right")
        ) / len(self.grid) - 1.0
        basis = np.column_stack([np.ones(len(t)), rank, 0.5 * (3 * rank**2 - 1)])
        return moments(
            row, basis, ((y.astype(float) - self.center) / self.scale).clip(-6, 6), n
        )

    @classmethod
    def estimate(cls, row, t, y, n, iterations=10):
        if (
            n < 2
            or iterations < 1
            or not len(y)
            or not y.std() > 0
            or len(np.unique(t)) < 2
        ):
            raise ValueError("need multiple times and observed variation")
        # Fixed bounds on standardized amplitudes protect against occasional
        # unit or linking errors in a weakly identified channel.
        clipped = np.clip(y, *np.quantile(y, [0.01, 0.99]))
        if clipped.std() <= 0:
            clipped = y
        grid = np.sort(t)
        mu = np.zeros(3)
        cov = np.diag([0.6, 0.3, 0.15])
        variance = 0.35
        init = cls(grid, float(clipped.mean()), float(clipped.std()), mu, cov, variance)
        gram, rhs, total = init.moments(row, t, y, n)
        ok = gram[:, 0, 0] > 0
        gram, rhs, total = gram[ok], rhs[ok], total[ok]
        for _ in range(iterations):
            center, spread, error = posterior(gram, rhs, total, mu, cov, variance)
            mu = center.mean(0)
            offset = center - mu
            cov = spread.mean(0) + offset.T @ offset / len(offset)
            cov = 0.5 * (cov + cov.T) + 1.0e-6 * np.eye(3)
            variance = max(0.0025, float(error.sum() / len(y)))
        return cls(grid, init.center, init.scale, mu, cov, variance)

    def predict(self, row, t, y, n):
        gram, rhs, total = self.moments(row, t, y, n)
        mu, _, residual = posterior(
            gram, rhs, total, self.mean, self.covariance, self.variance
        )
        count = gram[:, 0, 0]
        # Smooth the average squared residual toward the reference variance.
        scatter = np.log((residual + 4 * self.variance) / (count + 4))
        scatter[count < 2] = np.nan
        features = np.column_stack([mu, scatter])
        features[count == 0] = np.nan
        return features


def features(obs: Records, n: int, confidence=None, *, limit=32, minimum=0.12):
    """Fit on the first n records and apply to each patient independently.

    The key list is used for schema alignment and deterministic tie breaks.
    There are no required keys, clinical dictionaries or response labels.
    """
    if not (2 <= n <= obs.n and limit > 0 and 0 < minimum <= 1):
        raise ValueError("invalid context or capacity")
    data = by_day(obs, confidence)
    start = np.searchsorted(data.channel, np.arange(len(data.keys) + 1))
    candidates = []
    for k, name in enumerate(data.keys):
        j = slice(start[k], start[k + 1])
        row = data.row[j]
        keep = row < n
        people = (np.bincount(row[keep], minlength=n) >= 4).sum()
        if (
            people >= minimum * n
            and data.value[j][keep].std() > 0
            and np.ptp(data.day[j][keep]) > 0
        ):
            candidates.append((-people, name, k))
    columns = []
    schema = []
    for _, name, k in sorted(candidates)[:limit]:
        j = slice(start[k], start[k + 1])
        row, t, y = (a[j] for a in [data.row, data.day, data.value])
        keep = row < n
        curve = Curve.estimate(row[keep], t[keep], y[keep], n)
        columns.append(curve.predict(row, t, y, obs.n))
        schema.append(name)
    if not columns:
        raise ValueError("not enough repeated measurements")
    return np.column_stack(columns), tuple(schema)
