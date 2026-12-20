"""Randomized studies on measured histories. Used only to draw and score trials."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from .product_records import CONTEXT

NUM = 96
BANDS = ("low", "five", "moderate", "strong")
LAWS = (
    "zero",
    "constant",
    "single",
    "pair",
    "triple",
    "offset",
    "progression",
    "smooth",
    "mixed",
)
MATCHED = {"single": 1, "pair": 2, "triple": 3}


@dataclass(frozen=True)
class Trial:
    treatment: np.ndarray
    observed: np.ndarray
    target: np.ndarray
    tag: dict
    indices: tuple


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return World(f["distribution"], f["motion"], f["order"], CONTEXT[-1])


def threshold(x, cut=0.5):
    return np.where(np.isfinite(x), np.where(x >= cut, 1.0, -1.0), 0.0)


@dataclass(frozen=True)
class World:
    grade: np.ndarray
    alternate: np.ndarray
    order: np.ndarray
    n: int

    def __post_init__(self):
        if (
            self.grade.ndim != 3
            or self.alternate.ndim != 3
            or self.grade.shape[:2] != self.alternate.shape[:2]
            or self.grade.shape[1] < 12
            or not 1 < self.n < len(self.grade)
        ):
            raise ValueError("incompatible source histories")
        d = self.grade.shape[1] * self.grade.shape[2]
        if not np.array_equal(np.sort(self.order), np.arange(d)):
            raise ValueError("different anonymous columns")
        for x in (self.grade, self.alternate):
            if np.isinf(x).any() or np.any(x < 0.0) or np.any(x > 1.0):
                raise ValueError("invalid percentiles")

    def draw(self, i, law):
        if not 0 <= i < NUM or law not in LAWS:
            raise ValueError("unknown mechanism")
        rng = np.random.default_rng([1716414, i])
        channels = rng.permutation(self.grade.shape[1])[:12]
        coords = rng.integers(0, self.grade.shape[2], size=12)
        w = self.grade[:, channels, coords].astype(float)
        z = np.nan_to_num(2 * w - 1)
        signs = threshold(w)
        left = self.alternate[
            :, channels[:3], rng.integers(0, self.alternate.shape[2], 3)
        ]
        # Generate this and all subsequent parameters identically across
        # laws so that common random numbers and prognosis stay paired.
        v = threshold(left, rng.uniform(0.33, 0.67, 3)).prod(1)
        cuts = rng.choice([1.0, -1.0], 3) * rng.uniform(0.10, 0.28, 3) + 0.5
        slope = rng.uniform(2.5, 7.0, 3)
        shifted = threshold(w[:, :3], cuts).prod(1)
        smooth = np.tanh(slope * (z[:, :3] - rng.uniform(-0.38, 0.38, 3))).prod(1)
        h = signs[:, :3].prod(1)
        contrast = {
            "zero": np.zeros(len(h)),
            "constant": np.zeros(len(h)),
            "single": signs[:, 0],
            "pair": signs[:, :2].prod(1),
            "triple": h,
            "offset": shifted,
            "progression": v,
            "smooth": smooth,
            "mixed": 0.55 * h - 0.45 * signs[:, 3:5].prod(1),
        }[law]
        band = BANDS[i % len(BANDS)]
        amount = (
            rng.uniform(0.02, 0.04),
            0.05,
            rng.uniform(0.07, 0.095),
            rng.uniform(0.12, 0.155),
        )[i % 4]
        delta = rng.choice([-1.0, 1.0]) * amount
        avg = rng.uniform(-0.055, 0.055)
        tau = avg + delta * contrast
        if law == "zero":
            tau *= 0.0
        background = (
            0.95 * z[:, 6]
            + 0.68 * z[:, 7]
            - 0.7 * np.sin(2 * z[:, 8])
            + 0.58 * z[:, 9] * z[:, 10]
            + rng.uniform(-0.75, 0.75) * signs[:, 0]
        )
        mid = 0.12 + 0.76 * expit(
            rng.uniform(-2.5, 2.5) + rng.uniform(0.45, 1.9) * background
        )
        risks = mid[:, None] + np.array([-0.5, 0.5]) * tau[:, None]
        if not np.isfinite(risks).all() or risks.min() <= 0 or risks.max() >= 1:
            raise ArithmeticError("invalid patient means")
        a = rng.integers(0, 2, self.n)
        y = (rng.random(self.n) < risks[np.arange(self.n), a]).astype(float)
        direct = channels * self.grade.shape[2] + coords
        indices = tuple(np.argsort(self.order)[direct[: MATCHED.get(law, 0)]])
        return Trial(
            a.astype(float),
            y,
            risks[self.n :],
            {
                "seed": i,
                "law": law,
                "band": band,
                "amplitude": float(amount),
                "baseline": float(mid[: self.n].mean()),
            },
            indices,
        )
