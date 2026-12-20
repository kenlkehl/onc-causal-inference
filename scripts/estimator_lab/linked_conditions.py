"""Vary assignment, risks, and effect modification independently for the scoring harness."""

from dataclasses import dataclass

import numpy as np

from .product_population import threshold

BASE = ("single", "pair", "triple")
OTHER = ("smooth", "movement")
POLICIES = ("observed", "random")
EFFECTS = ("zero", "constant", "one", "two", "three")


@dataclass(frozen=True)
class Draw:
    prob: np.ndarray
    risks: np.ndarray
    a: np.ndarray
    y: np.ndarray
    effect: str


def draw(pop, i, shape, policy):
    if i < 0 or shape not in BASE + OTHER or policy not in POLICIES:
        raise ValueError("unknown design")
    # Common patients, random numbers, modifiers and auxiliary predictors
    # across the five confounding laws and the two policies.
    r = np.random.default_rng([5001297, i])
    c = r.permutation(pop.grade.shape[1])[:10]
    k = r.integers(pop.grade.shape[2], size=len(c))
    grade = pop.grade[:, c, k].astype(float)
    w = threshold(grade)
    other = pop.alternate[:, c[:3], r.integers(pop.alternate.shape[2], size=3)]
    shift = r.uniform(0.32, 0.68, size=3)
    smooth = np.tanh(r.uniform(4.0, 11.0, size=3) * (grade[:, :3] - shift))
    h = {
        "single": w[:, 0],
        "pair": w[:, 0] * w[:, 1],
        "triple": w[:, :3].prod(1),
        "smooth": np.nan_to_num(smooth).prod(1),
        "movement": threshold(other, shift).prod(1),
    }[shape]
    # Each component can have either sign. Arms are feasible by construction
    # without winsorizing risks or changing a constant effect.
    center = r.uniform(0.22, 0.78)
    swing = (min(center, 1.0 - center) - 0.112) * r.uniform(0.65, 1.0)
    main = (
        0.68 * h
        + r.choice([-1.0, 1.0]) * 0.22 * w[:, 6]
        + r.choice([-1.0, 1.0]) * 0.10 * w[:, 7]
    )
    mid = center + swing * main
    effect = EFFECTS[i % len(EFFECTS)]
    start = r.choice([0, 3])
    direction = r.choice([-1.0, 1.0])
    level = r.uniform(-0.045, 0.045)
    amplitude = direction * r.uniform(0.035, 0.16)
    constant = direction * r.uniform(0.015, 0.17)
    d = EFFECTS.index(effect) - 1
    delta = np.full(len(mid), 0.0 if d < 0 else constant)
    if d > 0:
        delta = level + amplitude * w[:, start : start + d].prod(1)
    risks = mid[:, None] + delta[:, None] * np.array([-0.5, 0.5])
    p = r.uniform(0.34, 0.66)
    t = r.choice([-1.0, 1.0]) * r.uniform(0.075, 0.235)
    obs = p + t * h[: pop.n] + r.choice([-1.0, 1.0]) * 0.025 * w[: pop.n, 8]
    prob = obs if policy == "observed" else np.full(pop.n, obs.mean())
    if not (((prob > 0) & (prob < 1)).all() and ((risks > 0) & (risks < 1)).all()):
        raise ArithmeticError("invalid true risks or propensities")
    a = (r.random(pop.n) < prob).astype(int)
    y = (r.random(pop.n) < risks[np.arange(pop.n), a]).astype(float)
    return Draw(prob, risks, a.astype(float), y, effect)
