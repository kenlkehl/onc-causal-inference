"""Probability-scale data generating process with a known risk difference.

The main generator's treatment and outcome equations are logistic, so a zero
treatment interaction there is a constant odds ratio, not a constant risk
difference. This process sets the outcome probabilities directly:

    e(C)      = sigmoid{log(3) * (C1 + C2)}
    p0(C)     = 0.30 + 0.10 * C1 + 0.10 * C2
    tau(M)    = 0.20 + gamma * M
    p1(C, M)  = p0(C) + tau(M)
    A = 1{U_A < e},  Y = 1{U_Y < p_A}

with C1, C2, M, D1, D2 independent and uniform on {-1, +1}. The uniforms are
stored, so cohorts with different ``gamma`` share covariates and treatments and
have paired outcomes.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

COVARIATES = ("C1", "C2", "M", "D1", "D2")


@dataclass(frozen=True)
class ProbabilityDGP:
    treatment_log_odds: tuple[float, float] = (float(np.log(3.0)), float(np.log(3.0)))
    baseline_risk: float = 0.30
    outcome_effects: tuple[float, float] = (0.10, 0.10)
    treatment_effect: float = 0.20
    gamma: float = 0.0

    def __post_init__(self) -> None:
        low = self.baseline_risk - sum(abs(b) for b in self.outcome_effects)
        high = self.baseline_risk + sum(abs(b) for b in self.outcome_effects)
        effects = (self.treatment_effect - abs(self.gamma), self.treatment_effect + abs(self.gamma))
        bounds = (low, high, low + effects[0], high + effects[1])
        if min(bounds) < -1e-12 or max(bounds) > 1 + 1e-12:
            raise ValueError(f"outcome probabilities leave [0, 1]: {bounds}")

    def propensity(self, frame: pd.DataFrame) -> np.ndarray:
        a, b = self.treatment_log_odds
        return 1.0 / (1.0 + np.exp(-(a * frame["C1"].to_numpy() + b * frame["C2"].to_numpy())))

    def p0(self, frame: pd.DataFrame) -> np.ndarray:
        a, b = self.outcome_effects
        return self.baseline_risk + a * frame["C1"].to_numpy() + b * frame["C2"].to_numpy()

    def tau(self, frame: pd.DataFrame) -> np.ndarray:
        return self.treatment_effect + self.gamma * frame["M"].to_numpy()

    def population(self) -> dict[str, float]:
        """Exact population quantities, by enumeration of the 32 covariate cells."""

        grid = pd.DataFrame(np.stack(np.meshgrid(*[[-1, 1]] * 5, indexing="ij"), -1).reshape(-1, 5),
                            columns=list(COVARIATES))
        e, p0, tau = self.propensity(grid), self.p0(grid), self.tau(grid)
        p1 = p0 + tau
        treated, control = (p1 * e).sum() / e.sum(), (p0 * (1 - e)).sum() / (1 - e).sum()
        ate = float(tau.mean())
        influence = p1 * (1 - p1) / e + p0 * (1 - p0) / (1 - e) + (tau - ate) ** 2
        return {"ate": ate, "unadjusted_difference": float(treated - control),
                "confounding_bias": float(treated - control - ate),
                "efficient_sd": float(np.sqrt(influence.mean()))}

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def generate_probability_cohort(n: int, seed: int, dgp: ProbabilityDGP) -> pd.DataFrame:
    """Covariates, uniforms, treatment, outcome, and oracle probabilities for one cohort."""

    streams = [np.random.default_rng(s) for s in np.random.SeedSequence([int(seed), 7001]).spawn(3)]
    frame = pd.DataFrame(streams[0].integers(0, 2, size=(n, 5)) * 2 - 1, columns=list(COVARIATES))
    frame.insert(0, "patient_id", [f"p{i:05d}" for i in range(n)])
    frame["uniform_treatment"] = streams[1].random(n)
    frame["uniform_outcome"] = streams[2].random(n)
    frame["propensity"] = dgp.propensity(frame)
    frame["p0"] = dgp.p0(frame)
    frame["tau"] = dgp.tau(frame)
    frame["p1"] = frame["p0"] + frame["tau"]
    probabilities = frame[["propensity", "p0", "p1"]].to_numpy()
    if (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("generated probabilities leave [0, 1]")
    frame["treatment"] = (frame["uniform_treatment"] < frame["propensity"]).astype(int)
    frame["y0"] = (frame["uniform_outcome"] < frame["p0"]).astype(int)
    frame["y1"] = (frame["uniform_outcome"] < frame["p1"]).astype(int)
    frame["outcome"] = np.where(frame["treatment"] == 1, frame["y1"], frame["y0"])
    return frame
