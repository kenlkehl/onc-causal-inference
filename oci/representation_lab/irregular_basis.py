"""Learn principal modes of sequences sampled on irregular days.

The fit reads only pre-index events. It needs neither a fixed list of tests
nor patient outcomes. Each patient contributes equal weight to the covariance
of a channel. Calendar time and visit order give two clocks for the same path.
"""

from dataclasses import dataclass

import numpy as np

from oci.trajectory_learning.observations import Records

from .random_curves import by_day


def _bins(y, row, right, start, size):
    """Integrate a step curve exactly over equal-width bins for each patient.

    Each observation owns the interval up to right[i] in (0, 1]. Accumulate
    within subjects to avoid making one patient's error depend on other rows.
    """
    if not len(row):
        return np.empty((0, size))
    who = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(row)]))
    left = np.r_[0.0, right[:-1]]
    left[start] = 0.0
    # Split at every grid boundary. Ties at the upper end stay in their bin.
    first = (size * left).astype(int).clip(0, size - 1)
    last = np.maximum(first, np.ceil(size * right).astype(int) - 1).clip(0, size - 1)
    count = last - first + 1
    owner = np.repeat(np.arange(len(y)), count)
    offset = np.arange(len(owner)) - np.repeat(np.cumsum(count) - count, count)
    col = first[owner] + offset
    weight = np.minimum(size * right[owner], col + 1) - np.maximum(
        size * left[owner], col
    )
    return np.bincount(
        who[owner] * size + col, weights=y[owner] * weight, minlength=len(start) * size
    ).reshape(len(start), size)


def grid(row, day, y, size, clock):
    """Sorted rows with one observation per day, after confidence resolution."""
    if clock not in ("visit", "calendar", "both") or size < 2:
        raise ValueError("unknown clock or invalid grid size")
    if not len(row):
        return (
            row,
            np.empty((0, size * (1 + (clock == "both")))),
            np.empty(0),
            np.empty(0, dtype=int),
        )
    start = np.r_[0, 1 + np.flatnonzero(np.diff(row))]
    stop = np.r_[start[1:], len(row)]
    k = stop - start
    parts = []
    if clock != "calendar":
        end = (np.arange(len(row)) + 1 - np.repeat(start, k)) / np.repeat(k, k)
        parts.append(_bins(y, row, end, start, size))
    if clock != "visit":
        t = np.asarray(day, float)
        duration = t[stop - 1] - t[start]
        pos = (t - np.repeat(t[start], k)) / np.repeat(
            np.where(k > 1, duration, 1.0), k
        )
        end = np.r_[0.5 * (pos[:-1] + pos[1:]), 1.0]
        end[stop - 1] = 1.0
        parts.append(_bins(y, row, end, start, size))
    # Root mean squared increments retain short-scale variability even if
    # the grid is coarser than a densely observed sequence.
    jumps = np.r_[0.0, np.diff(y)]
    jumps[start] = 0.0
    energy = np.sqrt(np.add.reduceat(jumps**2, start) / np.maximum(1, k - 1))
    energy[k == 1] = np.nan
    return row[start], np.column_stack(parts), energy, k


def _scale(x):
    clipped = x.clip(*np.quantile(x, [0.01, 0.99]))
    if clipped.std() <= 0:
        clipped = x
    return float(clipped.mean()), float(clipped.std())


@dataclass(frozen=True)
class Mode:
    key: str
    center: float
    scale: float
    mean: np.ndarray
    axes: np.ndarray


@dataclass(frozen=True)
class Basis:
    modes: tuple[Mode, ...]
    clock: str
    size: int

    @classmethod
    def fit(
        cls,
        obs: Records,
        n: int,
        confidence=None,
        *,
        limit=32,
        minimum=0.12,
        clock="both",
        size=16,
        rank=6,
    ):
        """Fit from the first n only. Selection matches the random-curve comparison."""
        if not (
            2 <= n <= obs.n
            and limit > 0
            and 0 < minimum <= 1
            and clock in ("visit", "calendar", "both")
            and 1 <= rank <= size
        ):
            raise ValueError("invalid cohort, capacity or grid")
        data = by_day(obs, confidence)
        start = np.searchsorted(data.channel, np.arange(len(data.keys) + 1))
        candidates = []
        for j, key in enumerate(data.keys):
            a = slice(start[j], start[j + 1])
            row = data.row[a]
            keep = row < n
            people = (np.bincount(row[keep], minlength=n) >= 4).sum()
            if (
                people >= minimum * n
                and data.value[a][keep].std() > 0
                and np.ptp(data.day[a][keep]) > 0
            ):
                candidates.append((-people, key, j))
        modes = []
        for _, key, j in sorted(candidates)[:limit]:
            a = slice(start[j], start[j + 1])
            keep = data.row[a] < n
            row, t, y = (u[a][keep] for u in [data.row, data.day, data.value])
            center, scale = _scale(y)
            z = ((y.astype(float) - center) / scale).clip(-6.0, 6.0)
            _, features, _, _ = grid(row, t, z, size, clock)
            mean = features.mean(0)
            x = features - mean
            eig, w = np.linalg.eigh(x.T @ x)
            axes = w[:, -rank:][:, ::-1].copy()
            signs = np.sign(axes[np.argmax(np.abs(axes), axis=0), np.arange(rank)])
            axes *= signs
            axes[:, eig[-rank:][::-1] < max(1.0, eig[-1]) * 1e-10] = 0.0
            modes.append(Mode(key, center, scale, mean, axes))
        if not modes:
            raise ValueError("not enough repeated measurements")
        return cls(tuple(modes), clock, size)

    def transform(self, obs: Records, confidence=None, *, rank=3, counts=False):
        """Apply to independent patients. Unseen channels are ignored."""
        if not 1 <= rank <= self.modes[0].axes.shape[1]:
            raise ValueError("invalid output rank")
        data = by_day(obs, confidence)
        keys = {k: i for i, k in enumerate(data.keys)}
        start = np.searchsorted(data.channel, np.arange(len(keys) + 1))
        out = np.full((obs.n, len(self.modes), rank + 1 + int(counts)), np.nan)
        for j, m in enumerate(self.modes):
            if m.key not in keys:
                continue
            i = keys[m.key]
            s = slice(start[i], start[i + 1])
            row, t, y = (u[s] for u in [data.row, data.day, data.value])
            z = ((y.astype(float) - m.center) / m.scale).clip(-6, 6)
            idx, x, energy, count = grid(row, t, z, self.size, self.clock)
            out[idx, j, :rank] = (x - m.mean) @ m.axes[:, :rank]
            out[idx, j, rank] = np.arcsinh(energy)
            if counts:
                out[idx, j, -1] = np.log1p(count)
        return out.reshape(obs.n, -1)
