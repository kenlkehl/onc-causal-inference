"""Learn one measurement at a time from dated records without clinical rules.

All channels use the same basis. Randomized factual observations determine
which combinations of time, value and recording intensity recur across
patients. The fit may account for an existing reader of the same histories.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve

from oci.trajectory_learning.observations import Records
from oci.trajectory_learning.panel import Scale


def basis(obs: Records, scale: Scale):
    """Continuous basis for any recorded series. No named measurement or cutoff.

    Include both timing and measurement variation. Dates use the mean age of
    the training observations as a common unit. A tie on a boundary is averaged.
    """
    p = len(scale.keys)
    keys = {k: i for i, k in enumerate(scale.keys)}
    mapping = np.array([keys.get(k, -1) for k in obs.keys], dtype=np.int32)
    channel = mapping[obs.channel]
    use = channel >= 0
    c = channel[use]
    ix = obs.row[use].astype(np.int64) * p + c
    age = -obs.day[use].astype(np.float64) / scale.days
    x = np.arcsinh(
        (obs.value[use].astype(np.float64) - np.array(scale.mean)[c])
        / np.array(scale.sd)[c]
    )
    size = obs.n * p

    def total(values=None):
        return np.bincount(ix, weights=values, minlength=size).astype(float)

    def minimum(v):
        a = np.full(size, np.inf)
        np.minimum.at(a, ix, v)
        a[~np.isfinite(a)] = 0.0
        return a

    count = total()

    def mean(v):
        return total(v) / np.maximum(count, 1.0)

    low = minimum(age)
    high = -minimum(-age)

    def at(t):
        select = age == t[ix]
        return total(x * select) / np.maximum(total(select), 1.0)

    first = at(high)
    final = at(low)
    m = mean(x)
    delta = x - m[ix]
    dt = mean(age)[ix] - age
    ss = total(dt**2)
    sxx = total(delta**2)
    dot = total(dt * delta)
    change = dot / (ss + 0.015)
    corr = dot / np.sqrt((ss + 0.015) * (sxx + 0.015))
    result = [
        count > 0,
        np.log1p(count),
        np.log1p(low),
        np.log1p(high - low),
        mean(np.log1p(age)),
        np.sqrt(ss / np.maximum(1.0, count)),
        m,
        np.sqrt(sxx / np.maximum(1.0, count - 1)),
        minimum(x),
        -minimum(-x),
        final,
        final - first,
        change,
        corr,
    ]
    for speed in (1.0, 4.0):
        w = np.exp(-speed * age)
        # Sum of weights captures concentration near the decision.
        result.extend(
            [np.log1p(total(w)), total(x * w) / np.maximum(total(w), 1.0e-10) - m]
        )
    result = np.stack(result, axis=1).reshape(obs.n, p, -1).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite series")
    return result


@dataclass
class Moments:
    """Patient covariance and off-diagonal response agreement, same coordinates."""

    gram: np.ndarray
    agreement: np.ndarray

    def __post_init__(self):
        if (
            self.gram.ndim != 2
            or self.gram.shape[0] != self.gram.shape[1]
            or self.gram.shape != self.agreement.shape
            or not len(self.gram)
            or not np.isfinite(self.gram).all()
            or not np.isfinite(self.agreement).all()
        ):
            raise ValueError("incompatible moments")

    @classmethod
    def observe(cls, x, y):
        """Direct reference implementation. Each row is one independent subject."""
        if (
            x.ndim != 2
            or y.ndim != 2
            or len(x) != len(y)
            or len(x) < 2
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError("unaligned subjects")
        n = len(x)
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        u = x.T @ y
        sub = x.T @ (x * np.sum(y * y, axis=1)[:, None])
        return cls((x.T @ x) / n, (u @ u.T - sub) / (n * (n - 1)))

    def remove(self, first, penalty=0.0):
        """Project the remaining columns off the first ones (usually prefit text)."""
        if not 0 < first < len(self.gram) or penalty < 0:
            raise ValueError("invalid removal")
        g = self.gram
        w = solve(
            g[:first, :first] + np.eye(first) * penalty,
            g[:first, first:],
            assume_a="pos",
        )

        def post(m):
            v = w.T @ m[:first, first:]
            z = m[first:, first:] - v - v.T + w.T @ m[:first, :first] @ w
            return (z + z.T) * 0.5

        return Moments(post(g), post(self.agreement))

    def remove_one(self, ix, w):
        """Remove one linear combination by exact rank-one residualization."""
        g = self.gram[:, ix] @ w
        denom = float(w @ g[ix])
        if not denom > 1.0e-10:
            raise ValueError("redundant direction")
        b = g / denom
        t = self.agreement[:, ix] @ w
        k = float(w @ t[ix])
        # With S = I - w b^T on the chosen support, replace M by S^T M S.
        gram = self.gram - np.outer(g, g) / denom
        r = t - b * (k * 0.5)
        both = np.outer(r, b)
        return Moments(gram, self.agreement - (both + both.T))


@dataclass(frozen=True)
class Picks:
    group: np.ndarray
    vector: np.ndarray
    score: np.ndarray

    def transform(self, x):
        if (
            x.ndim != 3
            or self.vector.shape != (len(self.group), x.shape[2])
            or not len(self.group)
            or self.group.min() < 0
            or self.group.max() >= x.shape[1]
        ):
            raise ValueError("wrong channel panel")
        return np.einsum("ijk,jk->ij", x[:, self.group, :], self.vector)


def choose(moments, width, rank, *, ridge=0.045, overlap=0.08):
    """Greedy grouped reduced rank regression on cross-patient agreement.

    The residuals determine which directions to retain. Return direct functions
    of each single channel, not functions of the residualized training matrix.
    """
    n = len(moments.gram)
    if width < 1 or n % width or ridge <= 0 or overlap < 0 or not 1 <= rank <= n:
        raise ValueError("invalid channel width or search")
    m = Moments(
        moments.gram.astype(float, copy=True),
        moments.agreement.astype(float, copy=True),
    )
    index = np.arange(n).reshape(n // width, width)

    def blocks(a):
        return a[index[:, :, None], index[:, None, :]]

    original = blocks(m.gram)
    penalty = overlap * original + ridge * np.eye(width)
    rows = []
    for _ in range(rank):
        a = blocks(m.agreement)
        b = blocks(m.gram) + penalty
        # Whiten all small local generalized eigenproblems simultaneously.
        low = np.linalg.cholesky(b)
        inv = np.linalg.inv(low)
        z = inv @ a @ inv.transpose(0, 2, 1)
        values, u = np.linalg.eigh((z + z.transpose(0, 2, 1)) * 0.5)
        g = int(np.argmax(values[:, -1]))
        score = values[g, -1]
        if not np.isfinite(score) or score <= 1.0e-8:
            break
        w = inv[g].T @ u[g, :, -1]
        w /= np.sqrt(w @ original[g] @ w)
        w *= 1 if w[np.argmax(np.abs(w))] >= 0 else -1
        m = m.remove_one(index[g], w)
        rows.append((g, w, score))
    if not rows:
        raise ValueError("no positive direction")
    return Picks(*[np.asarray(col) for col in zip(*rows, strict=True)])
