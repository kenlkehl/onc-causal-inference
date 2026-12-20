"""Evaluation only. Simulate benefits from unfamiliar functions of dated records.

All calendar scales, channel choices, centering, overlap and effect magnitudes
are set using only the study's context and fresh draws. No treatment estimator
receives these variables or the observations used to construct them.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from oci.trajectory_learning.observations import Records

from . import reader_trials as trials

SINGLE = ("burden", "contrast", "random_surface")
ALTERNATIVES = (*SINGLE, "pair", "triple")
CONTROLS = ("zero", "common")
LAWS = (*ALTERNATIVES, *CONTROLS)
DESIGNS = tuple((k, r) for k in LAWS for r in range(2 if k in ALTERNATIVES else 1))


@dataclass(frozen=True)
class Stream:
    row: np.ndarray
    time: np.ndarray
    z: np.ndarray


@dataclass(frozen=True)
class Histories:
    n: int
    size: int
    channels: tuple[Stream, ...]

    @classmethod
    def collect(cls, data: Records, n):
        if not 128 <= n < data.n:
            raise ValueError("need training and query records")
        # Sort by channel label after collapsing duplicate dates. Identical
        # histories with different integer channel identifiers stay comparable.
        j = np.lexsort((data.value, data.day, data.row, data.channel))
        if not len(j):
            raise ValueError("no observations")
        r, c, t, y = (a[j] for a in (data.row, data.channel, data.day, data.value))
        first = np.r_[
            0,
            np.flatnonzero((r[1:] != r[:-1]) | (c[1:] != c[:-1]) | (t[1:] != t[:-1]))
            + 1,
        ]
        value = np.add.reduceat(y.astype(float), first) / np.diff(np.r_[first, len(y)])
        r = r[first]
        cuts = np.searchsorted(c[first], np.arange(len(data.keys) + 1))
        # Smoothly compress elapsed time from the index date in days.
        age = np.log1p(-t[first].astype(float) / 30.0)
        streams = []
        for idx in np.argsort(data.keys):
            a = slice(cuts[idx], cuts[idx + 1])
            row = r[a]
            keep = row < n
            if (np.bincount(row[keep], minlength=n) >= 3).mean() < 0.40:
                continue
            lo, hi = np.quantile(value[a][keep], [0.02, 0.98])
            if hi <= lo:
                continue
            scale = np.quantile(age[a][keep], 0.75)
            if not scale > 0.01:
                continue
            trimmed = value[a][keep].clip(lo, hi)
            x = np.arcsinh((value[a] - trimmed.mean()) / trimmed.std())
            streams.append(Stream(row, (age[a] / scale).clip(0, 4), x.clip(-4, 4)))
        if len(streams) < 10:
            raise ValueError("insufficient types of measurement")
        return cls(n, data.n, tuple(streams))

    def feature(self, k, mode, rng):
        """Averages regularized toward the training population's weighted level."""
        v = self.channels[k]
        keep = v.row < self.n

        def integrate(signal, weight):
            avg = np.average(signal[keep], weights=weight[keep])
            total = np.bincount(v.row, weights=weight, minlength=self.size)
            dev = np.bincount(
                v.row, weights=weight * (signal - avg), minlength=self.size
            )
            return dev / (1 + total)

        slope = rng.uniform(0.4, 2.6) * rng.choice([-1.0, 1.0])
        x = np.tanh(slope * (v.z - rng.uniform(-0.9, 0.9)))
        width = rng.uniform(0.16, 0.6)

        def kernel(center):
            return np.exp(-0.5 * ((v.time - center) / width) ** 2)

        if mode == "burden":
            out = integrate(x, kernel(rng.uniform(0, 1.3)))
        elif mode == "contrast":
            start = rng.uniform(0, 0.55)
            finish = start + rng.uniform(0.45, 1.1)
            out = integrate(x, kernel(start)) - integrate(x, kernel(finish))
        elif mode == "random_surface":
            # A finite sample from a smooth random function on time and value.
            w = rng.normal(size=(12, 2)) * rng.uniform([1.0, 0.35], [5.0, 1.8])
            offset = rng.uniform(0, 2 * np.pi, len(w))
            weights = rng.normal(size=len(w))
            signal = np.zeros(len(v.row))
            for (a, b), phase, coef in zip(w, offset, weights, strict=True):
                signal += np.cos(a * v.time + b * v.z + phase) * coef
            out = integrate(signal, np.exp(-v.time * rng.uniform(0, 1.4)))
        else:
            raise ValueError("unknown temporal process")
        return trials.normalize(out, self.n).clip(-3, 3)


def sample(history, site, law, rep):
    if (law, rep) not in DESIGNS or not 0 <= site < 6:
        raise ValueError("unknown design")
    j = LAWS.index(law)
    seed = (9053526, site, j, rep)
    rng = np.random.default_rng(seed)
    p = rng.choice(len(history.channels), size=10, replace=False)
    modes = rng.choice(SINGLE, 10).tolist()
    if law in SINGLE:
        modes[0] = law
    signals = [
        history.feature(k, label, rng) for k, label in zip(p, modes, strict=True)
    ]
    n = history.n

    def centered(v):
        return trials.normalize(v, n).clip(-3.0, 3.0)

    if law in CONTROLS:
        effect = np.zeros(history.size)
    else:
        k = {"pair": 2, "triple": 3}.get(law, 1)
        effect = centered(np.prod(signals[:k], axis=0))
    # Sometimes one modifier also drives prognosis and treatment policy.
    shared = bool((site + j + rep) % 2) and law not in CONTROLS
    first = signals[0] if shared else signals[3]
    common = centered(first + rng.uniform(0.3, 0.9) * signals[4] * signals[5])
    other = centered(signals[6] + rng.normal(0, 0.4) * signals[7])
    risk = centered(
        common * rng.uniform(0.45, 1.45)
        + other * rng.uniform(0.25, 0.95)
        + rng.uniform(0.25, 0.9) * signals[8]
    )
    assignment = centered(
        rng.choice([-1.0, 1.0]) * common
        + rng.normal(0, 0.7) * other
        + rng.uniform(0.2, 0.75) * signals[9]
    )
    rate = float(rng.uniform(0.16, 0.84))
    eta = assignment[:n] * rng.uniform(0.75, 2.3)
    prop = 0.035 + 0.93 * expit(eta + trials.intercept(eta, rate, 0.035))
    size = "small" if (site // 2 + j + rep) % 2 == 0 else "large"
    if law == "zero":
        size = "zero"
    return trials.Surface(n, seed, risk, effect, prop, rate, common, law, size), shared


def generate(histories, site):
    for law, rep in DESIGNS:
        surface, shared = sample(histories, site, law, rep)
        for ot in trials.ENDPOINTS:
            for policy in trials.POLICIES:
                yield shared, trials.observe(surface, ot, policy)
