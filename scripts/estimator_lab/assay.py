"""Synthetic serial assay panels without a name map for the estimator.

The simulator creates dated strings with measured values and defines the
treatment assignment and outcome from summaries of the displayed numbers.
Only strings and dates go to the learned input projection.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from oci.estimator_lab.study import ENDPOINTS

from .mixed_panel import observe

LAWS = ("null", "constant", "level", "change", "curve", "pair", "triple")


@dataclass
class Panels:
    observed: np.ndarray
    identifier: tuple
    day: np.ndarray
    style: np.ndarray
    order: np.ndarray

    def measurements(self):
        values = self.observed
        w = values.shape[1] // 3
        start = values[:, :w].mean(1)
        late = values[:, -w:].mean(1)
        middle = values[:, w:-w].mean(1)
        return np.stack(
            [np.median(values, axis=1), late - start, middle - (start + late) / 2], axis=2
        )

    def notes(self, k, *, mode="near"):
        if mode not in ("near", "around", "alternating", "away"):
            raise ValueError("unknown measurement protocol")
        history = []
        for j, t in enumerate(self.day[k]):
            phrases = []
            for i in self.order[k, j]:
                label = self.identifier[i]
                value = f"{self.observed[k, j, i]:.3f}"
                style = self.style[k, j, i]
                if mode == "near":
                    phrase = (
                        f"{label} {value}",
                        f"{label}: {value}",
                        f"repeat {label} = {value}",
                        f"current {label} {value}",
                    )[style]
                elif mode == "away":
                    phrase = (
                        f"{label} now {value}",
                        f"{label} was at {value}",
                        f"{value} for {label}",
                        f"result for {label} is {value}",
                    )[style]
                elif mode == "alternating":
                    phrase = (
                        f"{label} {value}",
                        f"{label} measured {value}",
                        f"{value} {label}",
                        f"{label}: {value}",
                    )[style]
                else:
                    phrase = (
                        f"{label} today was {value}",
                        f"latest {label} {value}",
                        f"{label} measured {value}",
                        f"{value} for {label}",
                    )[style]
                phrases.append(phrase)
            history.append(
                {"day_from_index": float(t), "text": "Serial tests. " + ". ".join(phrases) + "."}
            )
        return history


def make(i, n=4608, *, p=12):
    rng = np.random.default_rng([6421832, i])
    names = []
    while len(names) < p:
        key = "".join(
            rng.choice(list("bcdfghjklmnpqrstvwxz")) + rng.choice(list("aeiou")) for _ in range(4)
        )
        if key not in names:
            names.append(key)
    r = int(rng.choice([9, 10, 11, 12]))
    duration = rng.uniform(45, 690, (n, 1))
    fraction = np.linspace(-1.0, 1.0, r)[None, :] + rng.uniform(-0.05, 0.05, (n, r))
    days = np.floor(duration * (fraction - 1.1) / 2)
    t = fraction[:, :, None]
    modes = rng.normal(size=(n, 3, p))
    trajectory = modes[:, 0:1] + t * modes[:, 1:2] + (1.5 * t * t - 0.5) * modes[:, 2:3]
    trajectory += rng.normal(size=(n, r, p)) * rng.uniform(0.06, 0.48, p)
    scale = np.exp(rng.uniform(-0.5, 4, p))
    variation = rng.uniform(0.08, 0.32, p)
    # Include additive, multiplicative and signed quantities. All answers
    # refer to measurements after rounding, exactly as printed.
    law = rng.integers(3, size=p)
    v = np.where(
        law == 0,
        scale * trajectory,
        np.where(
            law == 1, scale * np.exp(variation * trajectory), scale * (1.0 + variation * trajectory)
        ),
    )
    style = rng.integers(4, size=(n, r, p))
    order = rng.random(size=(n, r, p)).argsort(axis=2)
    return Panels(v.round(3), tuple(names), days, style, order)


def cases(i, raw, n):
    """Regenerate the same tasks for any representation of the panels."""
    x = (raw - raw[:n].mean(0)) / raw[:n].std(0).clip(1.0e-6)
    h = np.tanh(1.6 * x)
    for j, law in enumerate(LAWS):
        rng = np.random.default_rng([226867, i, j])
        m = rng.permutation(h.shape[1])
        a = h[:, m[0], 0]
        b = h[:, m[1], 1]
        v = h[:, m[2], 2]
        conf = h[:, m[3], 0]
        shared = h[:, m[4], 1]
        other = h[:, m[5], 2]
        term = {
            "null": 0.0,
            "constant": 0.0,
            "level": a,
            "change": b,
            "curve": v,
            "pair": a * b,
            "triple": a * b * v,
        }[law]
        average = rng.uniform(-0.095, 0.095) if law != "null" else 0.0
        strength = rng.choice([-1.0, 1.0]) * rng.uniform(0.11, 0.25)
        level = rng.uniform(0.24, 0.76)
        amount = min(0.19, min(level, 1.0 - level) - 0.5 * (abs(average) + abs(strength)))
        base = level + amount * (0.49 * conf + 0.36 * shared + 0.15 * other)
        effect = average + strength * term
        risk = base[:, None] + np.asarray(effect).reshape(-1, 1) * np.array([-0.5, 0.5])
        choice = (
            rng.uniform(-0.9, 0.9)
            + rng.uniform(0.7, 1.65) * conf
            + rng.uniform(0.5, 1.25) * shared
            - 0.45 * b
        )
        assignment = rng.binomial(1, 0.03 + 0.94 * expit(choice[:n]))
        for ot in ENDPOINTS:
            y, target, unit, event, horizon = observe(ot, rng, assignment, risk[:n], risk[n:])
            yield ot, law, assignment, y, event, horizon, target, unit
