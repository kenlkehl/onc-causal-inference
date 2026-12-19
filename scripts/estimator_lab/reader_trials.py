"""Scorer-only response mechanisms for the reserved measurement experiment.

This module consumes a patient table to simulate studies. Only single-arm
factual observations from the context may pass to the predictor. Outcome
functions and even the identities of the chosen factors stay in the scorer.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit

LAWS = (
    "zero",
    "common",
    "link",
    "single",
    "rare",
    "pair",
    "triple",
    "boundary",
    "hierarchy",
    "many",
)
POLICIES = ("random", "observed")
ENDPOINTS = ("binary", "continuous", "rmst")
REPEATS = 4


def normalize(z, n):
    s = z[:n].std()
    if not np.isfinite(s) or s < 1.0e-7:
        raise ValueError("unusable variation")
    return (z - z[:n].mean()) / s


def ranks(x, n):
    """Mid-ranks are defined using context values alone. Missing values are neutral."""
    if x.ndim != 2 or x.shape[1] != 78 or not 128 <= n < len(x) or np.isinf(x).any():
        raise ValueError("expected 70 common and 8 study-specific columns")
    u = np.full(x.shape, 0.5, dtype=float)
    for j, v in enumerate(x.T):
        valid = np.isfinite(v)
        ref = np.sort(v[:n][valid[:n]])
        if len(ref) < 0.20 * n or ref[0] == ref[-1]:
            continue
        t = v[valid]
        lo = np.searchsorted(ref, t)
        hi = np.searchsorted(ref, t, side="right")
        u[valid, j] = (lo + hi) / (2 * len(ref))
    if (u[:n].std(0) > 0.11).sum() < 16:
        raise ValueError("inadequate number of eligible factors")
    return u


@dataclass
class Population:
    u: np.ndarray
    n: int
    rng: np.random.Generator

    def choose(self, what="any", exclude=()):
        caps = {
            "common": (0, 40),
            "timing": (40, 70),
            "unique": (70, 78),
            "any": (0, 78),
        }
        cols = np.arange(*caps[what])
        choices = np.setdiff1d(cols, exclude)
        active = choices[self.u[: self.n, choices].std(0) > 0.11]
        if not len(active):
            raise ValueError("no eligible factors in requested domain")
        return int(self.rng.choice(active))

    def component(self, j, *, step=None):
        """Scaled nonlinear score of one feature. Fall back to ranks for ties."""
        x = self.u[:, j]
        rng = self.rng
        kind = rng.integers(4) if step is None else (0 if step else rng.integers(1, 4))
        if kind == 0:
            t = (x > rng.uniform(0.28, 0.72)).astype(float)
        elif kind == 1:
            t = np.cos((x - rng.uniform(-0.18, 0.18)) * np.pi * rng.uniform(0.85, 1.95))
        elif kind == 2:
            t = np.tanh((x - rng.uniform(0.25, 0.75)) * rng.uniform(3.0, 12.0))
        else:
            t = np.abs(x - rng.uniform(0.2, 0.8))
        if t[: self.n].std() < 0.075:
            t = x
        return rng.choice([-1.0, 1.0]) * normalize(t, self.n).clip(-3.0, 3.0)

    def centered(self, z):
        u = normalize(z, self.n)
        return normalize(u.clip(-2.25, 2.25), self.n)

    def product(self, k):
        for _ in range(100):
            cols = []
            for _j in range(k):
                cols.append(self.choose(exclude=cols))
            g = np.prod([self.component(j) for j in cols], axis=0)
            if np.std(g[: self.n]) > 0.25:
                return self.centered(g)
        raise ArithmeticError("cannot draw a variable product")

    def part(self, law):
        if law in ("zero", "common", "link"):
            return np.zeros(len(self.u))
        if law == "single":
            return self.component(self.choose("unique"))
        if law == "rare":
            for _ in range(200):
                a, b = [
                    self.component(self.choose(t), step=True)
                    for t in ("timing", "common")
                ]
                hit = (a > 0) & (b > 0)
                if 0.055 <= hit[: self.n].mean() <= 0.24:
                    return hit.astype(float)
            raise ArithmeticError("cannot draw a subgroup")
        if law == "pair":
            a, b = [self.component(self.choose(t)) for t in ("common", "timing")]
            return a * b
        if law == "triple":
            return np.prod(
                [
                    self.component(self.choose(t), step=True)
                    for t in ("common", "timing", "unique")
                ],
                axis=0,
            )
        if law == "boundary":
            # Three-dimensional treatment transition with a non-axis-aligned boundary.
            a, b, c = [
                self.component(self.choose(t), step=False)
                for t in ("unique", "common", "timing")
            ]
            return np.tanh(self.rng.uniform(1.2, 3.2) * (a * b - 0.65 * c + 0.35 * a))
        if law == "hierarchy":
            a, b, c = [
                self.component(self.choose(t)) for t in ("unique", "common", "timing")
            ]
            return self.rng.uniform(0.3, 0.9) * a + 0.65 * a * b + a * b * c
        if law == "many":
            return sum(self.rng.normal() * self.product(k) for k in (1, 2, 3, 1, 2, 3))
        raise ValueError("unknown treatment mechanism")

    def contrast(self, law):
        for _ in range(64):
            v = self.part(law)
            if law in ("zero", "common", "link"):
                return v
            if v[: self.n].std() > 0.16:
                z = self.centered(v).clip(-3.0, 3.0)
                if z[: self.n].std() > 0.60:
                    return z
        raise ArithmeticError("inadequate treatment contrast variation")


def intercept(z, rate, floor):
    lo, hi = -15.0, 15.0
    for _ in range(48):
        mid = (lo + hi) * 0.5
        if floor + (1 - 2 * floor) * expit(z + mid).mean() < rate:
            lo = mid
        else:
            hi = mid
    return (lo + hi) * 0.5


@dataclass(frozen=True)
class Surface:
    n: int
    seed: tuple
    risk: np.ndarray
    signal: np.ndarray
    policy: np.ndarray
    rate: float
    common: np.ndarray
    law: str
    size: str


def mechanism(u, n, site, law, repeat):
    if (
        law not in LAWS
        or not 0 <= repeat < REPEATS
        or not 0 <= site < 3
        or not 128 <= n < len(u)
    ):
        raise ValueError("invalid scenario")
    index = LAWS.index(law)
    seed = (773057, site, index, repeat)
    rng = np.random.default_rng(seed)
    p = Population(u, n, rng)
    # Prognosis and selection share a nonlinear input. Both have other terms too.
    shared = p.product(int(rng.choice([1, 1, 2, 3])))
    adjustment = p.product(int(rng.choice([1, 2])))
    risk = p.centered(
        rng.uniform(0.5, 1.2) * shared
        + rng.uniform(0.2, 0.9) * adjustment
        + rng.uniform(0.3, 0.9) * p.product(1)
        + rng.uniform(0.1, 0.8) * p.product(2)
    ).clip(-3.0, 3.0)
    drive = p.centered(
        rng.choice([-1, 1]) * rng.uniform(0.5, 1.3) * shared
        + rng.normal(0.0, 0.45) * adjustment
        + 0.55 * p.product(1)
        + 0.4 * p.product(2)
    )
    rate = float(
        [0.16, 0.36, 0.60, 0.82][(repeat + index + site) % 4] + rng.uniform(-0.04, 0.04)
    )
    eta = drive[:n] * rng.uniform(0.65, 2.25)
    pi = 0.035 + 0.93 * expit(eta + intercept(eta, rate, 0.035))
    signal = p.contrast(law)
    # Each law gets both magnitudes in every site. The rotated design avoids
    # coupling the strength tier to the same treatment prevalence in every cell.
    size = "small" if ((repeat + 2 * site + index) % 4) < 2 else "large"
    if law == "zero":
        size = "zero"
    return Surface(n, seed, risk, signal, pi, rate, shared, law, size)


def scaled_means(s, endpoint):
    """Draw outcome levels and effects, allowing genuine absolute and link-scale constants."""
    rng = np.random.default_rng((*s.seed, 813, ENDPOINTS.index(endpoint)))
    small = s.size == "small"
    continuous = endpoint == "continuous"
    a = s.law
    side = rng.uniform(0, 1)
    sign = rng.choice([-1.0, 1.0])
    unit = float(np.exp(rng.uniform(-1.2, 1.5))) if continuous else 1.0
    if continuous:
        location = rng.uniform(-3.0, 3.0)
        middle = location + rng.uniform(0.30, 1.5) * s.risk
        if a == "link":
            # Positive conditional mean with a constant relative multiplier.
            middle = rng.uniform(1.25, 3.0) * np.exp(0.36 * s.risk)
            effect = (
                sign
                * middle
                * (rng.uniform(0.025, 0.09) if small else rng.uniform(0.11, 0.40))
            )
        elif a == "zero":
            effect = 0.0
        elif a == "common":
            effect = sign * (
                rng.uniform(0.03, 0.20) if small else rng.uniform(0.25, 1.2)
            )
        else:
            amp = rng.uniform(0.065, 0.22) if small else rng.uniform(0.32, 0.86)
            effect = rng.uniform(-0.5, 0.5) + sign * amp * s.signal
        return unit * np.column_stack(
            (middle - side * effect, middle + (1.0 - side) * effect)
        ), unit

    center = rng.uniform(-2.45, 2.45)
    slope = rng.uniform(0.32, 1.6)
    baseline = expit(center + slope * s.risk)
    if a == "link":
        shift = sign * (rng.uniform(0.10, 0.38) if small else rng.uniform(0.55, 1.55))
        mean = expit(logit(baseline)[:, None] + shift * (np.arange(2) - side))
        return mean, unit
    if a == "zero":
        effect = np.zeros(len(baseline))
        bound = 0.0
    elif a == "common":
        bound = rng.uniform(0.008, 0.04) if small else rng.uniform(0.05, 0.22)
        effect = np.full(len(baseline), sign * bound)
    else:
        amp = rng.uniform(0.014, 0.041) if small else rng.uniform(0.062, 0.135)
        offset = rng.uniform(-0.10, 0.10)
        effect = offset + sign * amp * s.signal
        bound = abs(offset) + 3.0 * amp
    # Set the midpoint in a corridor determined by the design. Each arm then
    # retains its requested difference without clipping based on query values.
    side = 0.5 + (side - 0.5) * min(1.0, (0.94 / max(1.0e-8, bound) - 1.0))
    slack = bound * max(side, 1.0 - side)
    middle = 0.008 + slack + (0.984 - 2.0 * slack) * baseline
    means = middle[:, None] + effect[:, None] * (np.arange(2) - side)
    if means.min() <= 0.0 or means.max() >= 1.0:
        raise ArithmeticError("infeasible mean")
    return means, unit


def mean_time(early, late, cut):
    return (
        -np.expm1(-early * cut) / early
        + np.exp(-early * cut) * (-np.expm1(-late * (1.0 - cut))) / late
    )


def rates(mean, ratio, cut):
    """Unique hazard scale with the requested mean time alive to horizon 1."""
    if (
        not 0.0 < cut < 1.0
        or np.any((mean <= 0.0) | (mean >= 1.0))
        or np.any(ratio <= 0.0)
        or not np.isfinite(mean).all()
        or not np.isfinite(ratio).all()
    ):
        raise ValueError("invalid horizon-normalized survival model")
    low = np.full_like(mean, -30.0, dtype=float)
    high = np.full_like(mean, 30.0, dtype=float)
    for _ in range(52):
        mid = 0.5 * (low + high)
        r = np.exp(mid)
        smaller = mean_time(r, r * ratio, cut) < mean
        high = np.where(smaller, mid, high)
        low = np.where(smaller, low, mid)
    early = np.exp(0.5 * (low + high))
    late = early * ratio
    if np.max(np.abs(mean_time(early, late, cut) - mean)) > 1.0e-9:
        raise ArithmeticError("survival mean calibration failed")
    return early, late


def survival(s, means, rng):
    n = s.n
    cut = rng.uniform(0.22, 0.72)
    delta = (
        0.0 if s.law == "zero" else rng.choice([-1.0, 1.0]) * rng.uniform(0.35, 1.45)
    )
    shape = rng.uniform(-0.8, 0.8) + rng.uniform(-0.6, 0.6) * s.common[:n]
    ratio = np.exp(shape[:, None] + delta * np.array([[-0.5, 0.5]]))
    early, late = rates(means[:n], ratio, cut)
    return early, late, cut


@dataclass
class Draw:
    treatment: np.ndarray
    response: np.ndarray
    event: np.ndarray | None
    horizon: float | None
    target: np.ndarray
    unit: float
    description: dict


def realized(s, arm, endpoint, means, unit):
    """Use fresh randomness unrelated to assignment, paired across policies."""
    rng = np.random.default_rng((*s.seed, 4810, ENDPOINTS.index(endpoint)))
    n = s.n
    t = arm.astype(int)
    idx = np.arange(n), t
    outcome = means[idx]
    event = None
    horizon = None
    censor = "none"
    if endpoint == "binary":
        y = (rng.random(n) < outcome).astype(float)
    elif endpoint == "continuous":
        hetero = np.exp(rng.uniform(-0.32, 0.32) * s.common[:n])
        hetero /= np.sqrt(np.mean(hetero**2))
        noise = (
            rng.standard_t(5, size=n) * np.sqrt(3.0 / 5.0)
            if rng.random() < 0.5
            else rng.normal(size=n)
        )
        y = outcome + unit * noise * hetero
    elif endpoint == "rmst":
        horizon = float(rng.choice([180, 365, 730, 1825]))
        early, late, cut = survival(s, means, rng)
        u = rng.exponential(size=n)
        time = (
            np.minimum(u / early[idx], cut)
            + np.maximum(0.0, u - cut * early[idx]) / late[idx]
        )
        if (s.seed[-1] + 2 * s.seed[1] + s.seed[2]) % 4 in (0, 3):
            rate = np.full(n, rng.uniform(0.04, 0.33))
            censor = "independent"
        else:
            # Conditional independence holds given the original measurements
            # and assignment. It need not hold given a lossy representation.
            direction = rng.choice([-1.0, 1.0])
            rate = 0.08 + 1.75 * expit(
                rng.uniform(-1.8, -0.2)
                + direction * (2.0 * arm - 1.0)
                + rng.uniform(-1.4, 1.4) * s.common[:n]
            )
            censor = "differential"
        stop = rng.exponential(size=n) / rate
        restricted = np.minimum(time, 1.0)
        event = ((time <= stop) & (time <= 1.0)).astype(float)
        y = horizon * np.minimum(restricted, stop)
        unit = horizon
    else:
        raise ValueError("unknown endpoint")
    scale = horizon if horizon else 1.0
    return y, event, horizon, scale * means[n:], unit, censor


def observe(s, endpoint, policy):
    if policy not in POLICIES or endpoint not in ENDPOINTS:
        raise ValueError("unknown observation process")
    rng = np.random.default_rng((*s.seed, 271))
    probability = s.policy if policy == "observed" else np.full(s.n, s.rate)
    arm = (rng.random(s.n) < probability).astype(float)
    means, unit = scaled_means(s, endpoint)
    y, event, horizon, target, unit, censor = realized(s, arm, endpoint, means, unit)
    level = (
        means[: s.n].mean(1)
        if endpoint != "continuous"
        else means[: s.n].mean(1) / unit
    )
    diff = (target[:, 1] - target[:, 0]) / unit
    summary = {
        "ot": endpoint,
        "law": s.law,
        "repeat": s.seed[-1],
        "size": s.size,
        "policy": policy,
        "censor": censor,
        "horizon": horizon,
        "pslow": float(probability.min()),
        "pshigh": float(probability.max()),
        "psmean": float(probability.mean()),
        "treated": float(arm.mean()),
        "risk": float(level.mean()),
        "risk_sd": float(level.std()),
        "ate": float(diff.mean()),
        "variation": float(diff.std()),
        "incomplete": float(((event == 0) & (y < horizon)).mean())
        if event is not None
        else 0.0,
    }
    return Draw(arm, y, event, horizon, target, unit, summary)
