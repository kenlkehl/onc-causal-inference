"""Raw-series simulator only. No assumed clinical channel names or target table."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from oci.trajectory_learning.observations import Records

from . import reader_trials as trial

LAWS = ("level", "change", "bend", "fluctuation", "pair", "triple", "common")


def scores(x, n):
    ref = np.sort(x[:n][np.isfinite(x[:n])])
    if len(ref) < 0.38 * n or np.ptp(ref) == 0:
        return None
    lo = np.searchsorted(ref, x, "left")
    hi = np.searchsorted(ref, x, "right")
    q = np.where(np.isfinite(x), (lo + hi) / (2 * len(ref)), 0.5) - 0.5
    if q[:n].std() < 0.08:
        return None
    return trial.normalize(q, n).clip(-3, 3)


def summaries(row, day, value, total):
    """Events from one channel, in any order. Time and value are paired."""
    result = np.full((total, 4), np.nan)
    if not len(row):
        return result
    ix = np.lexsort((value, day, row))
    r, t, y = (np.asarray(z)[ix] for z in (row, day, value))
    pick = np.r_[0, 1 + np.flatnonzero((np.diff(r) != 0) | (np.diff(t) != 0))]
    y = np.add.reduceat(y.astype(float), pick) / np.diff(np.r_[pick, len(r)])
    t = t[pick].astype(float)
    r = r[pick]
    first = np.r_[0, 1 + np.flatnonzero(np.diff(r))]
    stop = np.r_[first[1:], len(r)]
    ok = stop - first >= 6
    first, stop = first[ok], stop[ok]
    # Average the two central samples. For an odd count use the midpoint
    # and its next neighbor. They are disjoint from the endpoint pairs.
    middle = (first + stop - 1) // 2

    def pair(vec, j):
        return 0.5 * (vec[j] + vec[j + 1])

    early, late = pair(y, first), pair(y, stop - 2)
    share = (pair(t, middle) - pair(t, first)) / (pair(t, stop - 2) - pair(t, first))
    bent = pair(y, middle) - (early + (late - early) * share)
    # Sum changes within each person independently, excluding boundary jumps.
    jumps = np.r_[0.0, np.where(np.diff(r) == 0, np.abs(np.diff(y)), 0.0)]
    total_step = np.add.reduceat(jumps, np.r_[0, 1 + np.flatnonzero(np.diff(r))])[ok]
    result[r[first]] = np.column_stack(
        [late, late - early, bent, total_step / (stop - first - 1)]
    )
    return result


@dataclass(frozen=True)
class Paths:
    z: np.ndarray
    n: int

    @classmethod
    def collect(cls, obs: Records, n):
        if not 128 <= n < obs.n:
            raise ValueError("need context and query")
        order = np.argsort(obs.channel, kind="stable")
        starts = np.searchsorted(obs.channel[order], np.arange(len(obs.keys) + 1))
        use = []
        for j in np.argsort(obs.keys):
            k = order[starts[j] : starts[j + 1]]
            eligible = obs.row[k] < n
            counts = np.bincount(obs.row[k][eligible], minlength=n)
            if (counts >= 6).mean() < 0.38 or not np.ptp(obs.value[k][eligible]) > 0:
                continue
            v = summaries(obs.row[k], obs.day[k], obs.value[k], obs.n)
            parts = [scores(x, n) for x in v.T]
            if all(x is not None for x in parts):
                use.append(np.column_stack(parts))
        if len(use) < 10:
            raise ValueError("insufficient distinct observed trajectories")
        return cls(np.stack(use, axis=1), n)


def mechanism(path, site, law):
    """Factual observation draws use a separate reader_trials.observe call."""
    n = path.n
    if not (0 <= site < 6 and law in LAWS):
        raise ValueError("wrong clinical setting")
    index = LAWS.index(law)
    seed = (3841167, site, index, 0)
    rng = np.random.default_rng(seed)

    def normalize(x):
        return trial.normalize(x, n).clip(-3, 3)

    def threshold(x):
        value = np.quantile(x[:n], rng.uniform(0.33, 0.67))
        return normalize((x > value).astype(float))

    # A single draw determines the candidate channels in each study.
    # There is no filtering based on the estimated curves or trial performance.
    channels = rng.choice(path.z.shape[1], size=10, replace=False)

    def column(j, k):
        return path.z[:, channels[j], k]

    if law == "common":
        effect = np.zeros(len(path.z))
    elif law == "pair":
        effect = normalize(column(0, 1) * column(1, 3))
    elif law == "triple":
        effect = normalize(
            threshold(column(0, 0)) * threshold(column(1, 1)) * threshold(column(2, 2))
        )
    else:
        effect = column(0, index)
    shared = normalize(column(3, 0) + rng.uniform(0.35, 1.2) * column(4, 1))
    shared_pair = normalize(column(5, 3) * column(6, 0))
    baseline = normalize(
        rng.uniform(0.45, 1.1) * shared
        + 0.55 * shared_pair
        + 0.45 * column(7, 2)
        + rng.uniform(0.4, 1) * column(8, 0)
    )
    select = normalize(
        rng.choice([-1.0, 1.0]) * shared
        + rng.normal(0, 0.65) * shared_pair
        + rng.uniform(0.35, 0.83) * column(9, 1)
    )
    rate = float(rng.uniform(0.19, 0.81))
    eta = select[:n] * rng.uniform(0.7, 1.9)
    pi = 0.035 + 0.93 * expit(eta + trial.intercept(eta, rate, 0.035))
    size = "small" if (site + index) % 2 == 0 else "large"
    return trial.Surface(n, seed, baseline, effect, pi, rate, shared, law, size)
