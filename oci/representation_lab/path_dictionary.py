"""Compress anonymous numerical contexts by forecasting other dates.

Build a tree in historical predictive-distribution space and choose a
non-overlapping cut using held-person, held-day prediction. Index patients
before n are the context. There are no treatment or outcome inputs.
"""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy.cluster.hierarchy import linkage

from . import random_curves as eb


@dataclass(frozen=True)
class Group:
    leaves: tuple[int, ...]
    children: tuple[int, ...]


def hierarchy(probability):
    """Ward clustering in square-root probability space."""
    p = np.asarray(probability, float)
    if (
        p.ndim != 2
        or len(p) < 2
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.allclose(p.sum(1), 1, atol=1e-6, rtol=1e-5)
    ):
        raise ValueError("expected one distribution per historical center")
    result = [Group((i,), ()) for i in range(len(p))]
    for a, b, _, _ in linkage(np.sqrt(p), method="ward"):
        i, j = int(a), int(b)
        result.append(Group(result[i].leaves + result[j].leaves, (i, j)))
    return result


def best_cut(nodes, values, capacity):
    """Exact maximizer of additive score with disjoint selected nodes."""
    y = np.asarray(values, float)
    if (
        capacity < 1
        or y.shape != (len(nodes),)
        or not nodes
        or not np.isfinite(y).all()
    ):
        raise ValueError("invalid selection objective")
    front = []
    for j, node in enumerate(nodes):
        possible = {0: (0.0, ())}
        if y[j] > 0:
            possible[1] = (float(y[j]), (j,))
        if node.children:
            left, right = node.children
            for r, (a, first) in front[left].items():
                for s, (b, second) in front[right].items():
                    if r + s <= capacity and a + b > possible.get(r + s, (-np.inf,))[0]:
                        possible[r + s] = (a + b, first + second)
        front.append(possible)
    return max(front[-1].values(), key=lambda t: t[0])


def grid_features(grid, t):
    u = (np.searchsorted(grid, t, "left") + np.searchsorted(grid, t, "right")) / len(
        grid
    ) - 1.0
    return np.column_stack([np.ones(len(t)), u, 0.5 * (3 * u**2 - 1)])


def dated(r, t, x):
    """Return one mean per day and index mapping back to *every* observation."""
    if not len(r):
        return r, t, x, np.zeros(0, dtype=int)
    order = np.lexsort((x, t, r))
    rows, days, values = r[order], t[order], x[order]
    start = np.r_[0, 1 + np.flatnonzero((np.diff(rows) != 0) | (np.diff(days) != 0))]
    count = np.diff(np.r_[start, len(rows)])
    inv = np.empty(len(r), int)
    inv[order] = np.repeat(np.arange(len(start)), count)
    centers = np.add.reduceat(values.astype(float), start) / count
    return rows[start], days[start], centers, inv


def leave_day(curve, r, t, x, n):
    """Posterior expected amount conditional on all *other* patient-days.

    A rank-one downdate is exact for fixed population parameters and working
    noise variance. The caller must keep the validation patients out of the
    parameter fit. Same-day repeats have already been pooled.
    """
    design = grid_features(curve.grid, t)
    y = ((x - curve.center) / curve.scale).clip(-6, 6)
    gram, rhs, total = eb.moments(r, design, y, n)
    center, cov, _ = eb.posterior(
        gram, rhs, total, curve.mean, curve.covariance, curve.variance
    )
    width = np.einsum("ij,ijk,ik->i", design, cov[r], design) / curve.variance
    pred = (center[r] * design).sum(1)
    if (width >= 1).any():
        raise ArithmeticError("degenerate leverage")
    omitted = (pred - width * y) / (1.0 - width)
    return curve.center + curve.scale * omitted


def fine_baseline(obs, learn):
    """Fixed center and scale for the *original* slots, estimated on fit patients."""
    display = np.full((len(obs.keys), 2), np.nan)
    stop = np.searchsorted(obs.channel, np.arange(len(obs.keys) + 1))
    for k, (left, right) in enumerate(pairwise(stop)):
        x = obs.value[left:right][learn[obs.row[left:right]]]
        if len(x) < 64 or not np.ptp(x) > 0:
            continue
        z = np.clip(x, *np.quantile(x, [0.01, 0.99]))
        if z.std() > 0:
            display[k] = z.mean(), z.std()
    return display


def score_node(rows, t, y, channel, learn, base, n):
    """Improvement in total standardized squared error on held patients."""
    i = learn[rows]
    j = (rows < n) & ~i
    a, b, c, _ = dated(rows[i], t[i], y[i])
    if (
        not j.any()
        or np.mean(np.bincount(a, minlength=n)[learn[:n]] >= 4) < 0.12
        or not np.ptp(c) > 0
    ):
        return 0.0
    estimated = eb.Curve.estimate(a, b, c, n)
    row, date, v, index = dated(rows[j], t[j], y[j])
    pred = leave_day(estimated, row, date, v, n)[index]
    mu, sd = base[channel[j]].T
    keep = np.isfinite(sd)
    if not keep.any():
        return 0.0
    true = ((y[j][keep] - mu[keep]) / sd[keep]).clip(-6, 6)
    fitted = ((pred[keep] - mu[keep]) / sd[keep]).clip(-6, 6)
    return float((true**2 - (true - fitted) ** 2).sum())


def compress(obs, probabilities, n, limit=32, seed=33676):
    """Return an unlabeled set of measurements, a slot map and diagnostics."""
    if not 128 <= n <= obs.n or len(probabilities) != len(obs.keys):
        raise ValueError("incompatible records")
    data = eb.by_day(obs)
    learn = np.zeros(obs.n, bool)
    learn[np.random.default_rng(seed).permutation(n)[: 3 * n // 4]] = True
    base = fine_baseline(data, learn)
    nodes = hierarchy(probabilities)
    bounds = np.searchsorted(data.channel, np.arange(len(obs.keys) + 1))

    def events(j):
        first = nodes[j].leaves
        parts = [np.arange(bounds[k], bounds[k + 1]) for k in first]
        ii = np.concatenate(parts)
        return tuple(
            field[ii] for field in (data.row, data.day, data.value, data.channel)
        )

    gains = []
    for j in range(len(nodes)):
        r, t, y, key = events(j)
        gains.append(score_node(r, t, y, key, learn, base, n))
    gain, choice = best_cut(nodes, gains, limit)
    if not choice:
        raise ValueError("no predictive repeated measurement")
    # The column order is based only on the fixed anonymous center indices.
    owner = np.full(len(data.keys), -1, dtype=int)
    columns = []
    for slot, j in enumerate(sorted(choice)):
        ids = np.asarray(nodes[j].leaves, dtype=int)
        if np.any(owner[ids] >= 0):
            raise AssertionError("non-disjoint cut")
        owner[ids] = slot
        r, t, y, key = events(j)
        row, day, x, _ = dated(r, t, y)
        keep = row < n
        curve = eb.Curve.estimate(row[keep], day[keep], x[keep], n)
        columns.append(curve.predict(row, day, x, obs.n))
    summary = {
        "selected": len(choice),
        "members": int((owner >= 0).sum()),
        "groups": sum(len(nodes[k].leaves) > 1 for k in choice),
        "gain": gain,
        "leaves_only": float(
            sum(
                sorted((max(x, 0.0) for x in gains[: len(obs.keys)]), reverse=True)[
                    :limit
                ]
            )
        ),
        "held_patients": int(n - learn.sum()),
    }
    return np.column_stack(columns), owner, summary
