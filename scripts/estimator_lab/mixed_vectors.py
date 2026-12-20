"""Matched populations for a study of simultaneous informative and weak directions.

The generating process, including the latent measurements, is available only
to this experiment. The estimator sees the factual Study and its own weights.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.special import expit

from oci.estimator_lab.study import ENDPOINTS, Study

from .development import Example

KINDS = ("normal", "mixed", "dependent")
PROFILES = tuple(product(KINDS, range(4)))
SIZES = (5000, 20000)
DIM = 500
QUERY = 768
LAWS = (
    "empty",
    "confounded",
    "main",
    "cross",
    "cross3",
    "hidden_pair",
    "selected_cross",
    "visible",
    "link",
)
POLICIES = ("randomized", "selected")


@dataclass(frozen=True)
class Patients:
    key: int
    observed: np.ndarray
    high: np.ndarray
    weak: np.ndarray
    n: int


def patients(key, *, n=SIZES[-1], d=DIM, q=QUERY):
    if not 0 <= key < len(PROFILES) or n <= 0 or q <= 0 or d < 40:
        raise ValueError("invalid patient dimensions")
    kind, rep = PROFILES[key]
    k = (14, 22, 15, 23)[rep]
    rng = np.random.default_rng([8883201, key])
    u = rng.normal(size=(n + q, d))
    high = u[:, :k].copy()
    if kind != "normal":
        m = k // 2
        raw = high[:, :m]
        high[:, :m] = (np.sign(raw) + rng.normal(0, 0.24, size=raw.shape)) / np.hypot(
            1.0, 0.24
        )
    if kind == "dependent":
        # A few traits partly explain other recorded traits. The
        # principal and independent orientations now both have limitations.
        high[:, 1:] = 0.88 * high[:, 1:] + np.sqrt(1.0 - 0.88**2) * high[:, :-1]
        u[:, k : k + 5] = 0.9 * u[:, k : k + 5] + np.sqrt(1.0 - 0.9**2) * high[:, :5]
    weak = u[:, k : k + 8].copy()
    h = high
    if kind == "dependent":
        # Unequal strengths after mixing, so even the population principal
        # axes need not equal the independent measurements.
        h = h @ np.linalg.qr(rng.normal(size=(k, k)))[0]
    u[:, :k] = h * rng.uniform(1.85, 4.2, size=k)
    orientation = np.linalg.qr(rng.normal(size=(d, d)))[0]
    return Patients(key, np.ascontiguousarray(u @ orientation), high, weak, n)


@dataclass(frozen=True)
class Potential:
    p: np.ndarray
    randomized: np.ndarray
    selected: np.ndarray
    outcomes: np.ndarray


def surface(data, law):
    """Conditional response index and paired treatment draws."""
    if law not in LAWS:
        raise ValueError("unknown treatment mechanism")
    rng = np.random.default_rng([204611, data.key, LAWS.index(law)])
    u, v, c, h, j, k, b = data.high[
        :, rng.choice(data.high.shape[1], 7, replace=False)
    ].T
    w, z, g, r = data.weak[:, rng.choice(data.weak.shape[1], 4, replace=False)].T
    # Most mechanisms do not use the first principal coordinate. Neither
    # the prognostic direction nor the modifier is passed to estimators.
    if rng.uniform() < 0.5:
        x, y, l = np.sign(u), np.sign(v), np.sign(c)
    else:
        x, y, l = np.tanh(1.7 * u), np.tanh(1.7 * v), np.tanh(1.7 * c)
    low = np.tanh(1.25 * z)
    hidden = np.tanh(1.25 * w)
    main = np.tanh(1.3 * h)
    conf = hidden
    if law in ("empty", "visible"):
        conf = main
    if law == "selected_cross":
        conf = x * hidden
    nuisance = np.tanh(j) * np.tanh(b)
    # A prognostic block includes effects that are shared with assignment
    # and effects which are unrelated to assignment.
    risk = 0.67 * conf + 0.22 * np.tanh(k) + 0.16 * nuisance
    if law not in ("empty", "visible"):
        risk += 0.12 * np.tanh(r)
    direction = rng.choice([-1.0, 1.0])
    tilt = (
        direction * rng.uniform(0.8, 1.95) * conf
        + rng.uniform(0.45, 1.05) * main
        + rng.uniform(0.25, 0.85) * nuisance
        + rng.uniform(-0.4, 0.4) * x
    )
    e = 0.045 + 0.91 * expit(rng.uniform(-1.05, 1.05) + tilt)
    random = rng.uniform(size=data.n)
    selected = (random < e[: data.n]).astype(float)
    randomized = (random < e[: data.n].mean()).astype(float)
    variation = {
        "main": low,
        "cross": x * low,
        "cross3": x * y * low,
        "hidden_pair": np.tanh(g) * low,
        "visible": x * y * l,
    }.get(law)
    offset = (
        0.0
        if law in ("empty", "selected_cross")
        else rng.choice([-1.0, 1.0]) * rng.uniform(0.01, 0.135)
    )
    size = (
        0.0
        if variation is None
        else rng.choice([-1.0, 1.0]) * rng.uniform(0.055, 0.225)
    )
    tau = offset if variation is None else offset + size * variation
    pad = 0.01 + 0.5 * (abs(offset) + abs(size))
    center = rng.uniform(-1.8, 1.8) + rng.uniform(0.52, 1.8) * risk
    middle = pad + (1.0 - 2.0 * pad) * expit(center)
    means = np.column_stack([middle - 0.5 * tau, middle + 0.5 * tau])
    if law == "link":
        means[:, 0] = expit(center)
        means[:, 1] = expit(center + rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 1.35))
    if not np.all((means > 0) & (means < 1)):
        raise ValueError("invalid conditional means")
    return Potential(e[: data.n], randomized, selected, means)


def observe(data, case, law, outcome, policy, n):
    """Shared outcome, exposure and censoring draws across sizes and policies."""
    if not 0 < n <= data.n or policy not in POLICIES or outcome not in ENDPOINTS:
        raise ValueError("invalid study")
    rng = np.random.default_rng(
        [872881, data.key, LAWS.index(law), ENDPOINTS.index(outcome)]
    )
    a = case.randomized if policy == "randomized" else case.selected
    p = case.outcomes[np.arange(data.n), a.astype(int)]
    target = case.outcomes[data.n :]
    m = case.outcomes[:n]
    unit = 1.0
    horizon = event = None
    if outcome == "binary":
        obs = (rng.uniform(size=data.n) < p).astype(float)
    elif outcome == "continuous":
        unit = rng.uniform(0.45, 5.0)
        center = rng.uniform(-8.0, 12.0)
        gain = rng.uniform(2.9, 6.8)
        # Tail behavior of the continuous noise differs across studies.
        err = (
            rng.standard_t(6, size=data.n) * np.sqrt(4.0 / 6.0)
            if rng.uniform() < 0.5
            else rng.normal(size=data.n)
        )
        obs = center + unit * (gain * (p - 0.5) + err)
        target = center + unit * gain * (target - 0.5)
        m = center + unit * gain * (m - 0.5)
    else:
        horizon = unit = float(rng.choice([180, 365, 730, 1095, 1825]))
        early = rng.uniform(0.20, 0.61)
        late = rng.uniform(0.64, 0.98)
        cutoff = rng.uniform(1.05, 1.52)
        when = np.where(
            rng.uniform(size=data.n) < p,
            rng.uniform(late, cutoff, size=data.n),
            rng.uniform(0.0, early, size=data.n),
        )
        miss = rng.uniform(0.08, 0.53, size=2)
        last = np.where(
            rng.uniform(size=data.n) < miss[a.astype(int)],
            rng.uniform(0.08, 0.98, size=data.n),
            1.0,
        )
        event = (when[:n] <= last[:n]).astype(float)
        obs = np.minimum(when, last) * horizon
        # Mean of min(U,1) in the late uniform component.
        restricted = 1.0 - 0.5 * (1.0 - late) ** 2 / (cutoff - late)
        target = horizon * (0.5 * early + (restricted - 0.5 * early) * target)
        m = horizon * (0.5 * early + (restricted - 0.5 * early) * m)
    study = Study(
        data.observed[:n],
        a[:n],
        obs[:n],
        data.observed[data.n :],
        outcome,
        event,
        horizon,
        data.observed.shape[1],
    )
    kind, rep = PROFILES[data.key]
    e = case.p[:n]
    # Expected bias under selection, before matching or regression.
    b = (
        np.average(m[:, 1], weights=e)
        - np.average(m[:, 0], weights=1.0 - e)
        - np.diff(m.mean(0))[0]
    ) / unit
    info = {
        "block": data.key,
        "kind": kind,
        "trial": rep,
        "law": law,
        "ot": outcome,
        "n": n,
        "policy": policy,
        "bias_expected": float(b),
        "selected_mean": float(e.mean()),
        "selected_sd": float(e.std()),
        "risk_mean": float(np.mean(target) / unit),
        "effect_mean": float(np.diff(target).mean() / unit),
        "effect_sd": float(np.diff(target).std() / unit),
        "horizon": 0.0 if horizon is None else horizon,
    }
    return Example(study, target, unit, info)
