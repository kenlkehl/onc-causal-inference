"""Synthetic evaluation only. Risk links constructed independently of the fitter.

An ordinary treatment study exposes only its context assignments and factual
outcomes. The recorded data here determine the simulated truths. They do
not supply patient-level targets or role indicators to any reader.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

LAWS = (
    "zero",
    "additive",
    "odds",
    "relative",
    "complement",
    "threshold",
    "single",
    "pair",
    "triple",
)
POLICIES = ("random", "observed")
SIZES = (1024, 4096, 16384)
PANELS = 20


def norm(x, n):
    y = x[:n]
    s = y.std(axis=0)
    if np.any(s < 1e-6) or not np.isfinite(x).all():
        raise ValueError("need variable complete features")
    return (x - y.mean(axis=0)) / s


def artificial(i, *, total=16384, query=1024):
    rng = np.random.default_rng([9524907, i])
    n = total + query
    joint = rng.normal(size=(n, 1))
    p = rng.uniform(0.065, 0.5, 16)
    binary = rng.uniform(size=(n, len(p))) < expit(
        np.log(p / (1.0 - p)) + joint * rng.uniform(-0.65, 0.65, len(p))
    )
    return np.column_stack((binary, 0.25 * joint + rng.normal(size=(n, 8))))


def factors(x, n, rng):
    """Select without names or inspecting phrase recovery. Use context only."""
    flags = []
    for j, v in enumerate(x[:n].T):
        if not np.isfinite(v).all():
            continue
        unique, count = np.unique(v, return_counts=True)
        if len(unique) == 2 and count.min() >= 0.015 * n:
            flags.append(j)
    if len(flags) < 8:
        raise ValueError("fewer than eight binary factors")
    return norm(x[:, rng.choice(flags, 8, replace=False)], n).T


def target(eta, state, n, law, amount, sign, spread):
    """On the context, match average effects across all nonzero models."""
    risk = expit(eta)
    if law == "zero":
        return np.column_stack((risk, risk))
    if law == "additive":
        lower = 0.003 + (0.994 - amount) * risk
        upper = lower + amount
    elif law == "odds":
        left, right = 0.0, 20.0
        for _ in range(55):
            t = 0.5 * (left + right)
            diff = expit(eta[:n] + t * 0.5) - expit(eta[:n] - t * 0.5)
            if diff.mean() < amount:
                left = t
            else:
                right = t
        shift = (left + right) / 4
        upper, lower = expit(eta + shift), expit(eta - shift)
    elif law == "relative":
        upper = risk
        lower = risk * (1.0 - amount / risk[:n].mean())
    elif law == "complement":
        lower = risk
        upper = 1 - (1.0 - risk) * (1.0 - amount / (1 - risk[:n].mean()))
    elif law in LAWS:
        if law == "threshold":
            raw = (risk > np.quantile(risk[:n], 0.68)).astype(float)
            if raw[:n].std() == 0:
                raw = (risk > risk[:n].mean()).astype(float)
        elif law == "single":
            raw = state[4]
        elif law == "pair":
            raw = state[4] * state[5]
        elif law == "triple":
            raw = state[4] * state[5] * state[6]
        code = norm(raw, n).clip(-2.6, 2.6)
        # Bound global amplitude, without using the query values. For skewed
        # products capping attenuates rare extremes and admits marginal signals.
        center = code[:n].mean()
        code -= center
        cap = 2.6 + abs(center)
        height = min(spread, (0.74 - amount) / cap)
        difference = amount + height * code
        upper_bound = amount + height * cap
        mid = 0.004 + 0.5 * upper_bound + (0.992 - upper_bound) * risk
        lower, upper = mid - difference * 0.5, mid + difference * 0.5
    else:
        raise ValueError("unknown comparison")
    y = np.column_stack((lower, upper))
    if not (
        y.min() > 0
        and y.max() < 1
        and np.isclose(np.mean(upper[:n] - lower[:n]), amount, atol=1e-10)
    ):
        raise ArithmeticError("unexpected risk or unmatched average")
    return y if sign > 0 else y[:, ::-1]


@dataclass(frozen=True)
class Population:
    n: int
    eta: np.ndarray
    state: np.ndarray
    amount: float
    sign: float
    spread: float
    assignment: dict
    coin: np.ndarray
    response: np.ndarray

    def observations(self, law, policy, n):
        if not 32 <= n <= self.n:
            raise ValueError("invalid study size")
        surface = target(
            self.eta, self.state, self.n, law, self.amount, self.sign, self.spread
        )
        e = self.assignment[policy][:n]
        a = (self.coin[:n] < e).astype(int)
        y = (self.response[:n] < surface[np.arange(n), a]).astype(int)
        return a, y, surface[:n], surface[self.n :], e


def population(x, n, key, *, clinical, large):
    if x.ndim != 2 or not 256 <= n < len(x):
        raise ValueError("need context and query patients")
    rng = np.random.default_rng([31429807, int(clinical), key, int(large)])
    state = factors(x[:, :40] if clinical else x, n, rng)
    a, b, c, d, _, _, _, h = state
    shared = rng.choice([-1, 1]) * a + 0.38 * b * c
    score = shared + 0.65 * b - 0.60 * d + 0.52 * c
    eta = rng.uniform(-1.7, 1.7) + rng.uniform(0.95, 2.05) * norm(score, n).clip(
        -3.0, 3.0
    )
    mean = expit(eta[:n]).mean()
    amount = min(
        rng.uniform(0.11, 0.22) if large else rng.uniform(0.025, 0.085),
        0.74 * min(mean, 1 - mean),
    )
    spread = rng.uniform(0.105, 0.195) if large else rng.uniform(0.04, 0.095)
    select = rng.choice([-1, 1]) * 0.78 * shared + 0.67 * h + rng.normal(0, 0.4) * d
    logodds = rng.uniform(-1.1, 1.1) + rng.uniform(0.8, 1.7) * norm(select, n)[:n].clip(
        -3.0, 3.0
    )
    pi = 0.035 + 0.93 * expit(logodds)
    return Population(
        n,
        eta,
        state,
        amount,
        float(rng.choice([-1, 1])),
        spread,
        {"random": np.full(n, pi.mean()), "observed": pi},
        rng.random(n),
        rng.random(n),
    )
