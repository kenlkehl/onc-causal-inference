"""Generate matched, complete binary studies with very different event rates.

The first and last blocks of patients are disjoint. An auxiliary independent
draw fixes the approximate marginal control rate. Only evaluation code
handles the pair of true conditional risks for new patients.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit

from oci.estimator_lab.study import Study

from .development import Example

RATES = (0.00015, 0.001, 0.01, 0.10, 0.35)
SIZES = (1024, 16384)
POLICIES = ("randomized", "confounded")
LAWS = ("zero", "common_odds", "common_difference", "mixed_sign")
COUNT = 18
WIDTH = 18
QUERY = 2048
SEED = 25366019


@dataclass(frozen=True)
class Population:
    index: int
    x: np.ndarray
    location: np.ndarray
    reference: np.ndarray
    log_ratio: np.ndarray
    e: np.ndarray
    draws: np.ndarray
    scale: float
    sign: int
    limit: int


def baseline(x, family):
    """Linear, threshold-dominated and non-monotone prognosis, with noise features."""
    h = 0.62 * x[:, 0] - 0.35 * x[:, 1] + 0.48 * (2.0 * x[:, 2] - 1.0)
    if family == 0:
        return h + 0.34 * x[:, 3] - 0.31 * x[:, 4]
    if family == 1:
        return (
            0.65 * h
            + 0.72 * (x[:, 3] > 0.2)
            - 0.4
            + 0.83 * x[:, 4] * (2.0 * x[:, 2] - 1.0)
        )
    return (
        0.7 * h
        + 0.69 * np.sin(1.5 * x[:, 3])
        + 0.39 * (x[:, 4] ** 2 - 1.0)
        - 0.34 * (x[:, 1] > 0.35)
    )


def people(i, *, limit=SIZES[-1], q=QUERY, auxiliary=32768):
    if i not in range(COUNT) or limit < 32 or min(q, auxiliary) < 1:
        raise ValueError("invalid population")
    gen = np.random.default_rng([SEED, i])
    width = gen.uniform(0.65, 1.65)
    f = gen.uniform(0.32, 0.67)
    x = gen.normal(size=(limit + q + auxiliary, WIDTH))
    x[:, [2, 8, 9, 10, 11, 12]] = x[:, [2, 8, 9, 10, 11, 12]] > gen.uniform(
        -0.85, 0.85, 6
    )
    z = width * baseline(x, i % 3)
    c = z[limit + q :]
    x = x[: limit + q]
    z = z[: limit + q]
    log_or = gen.uniform(0.48, 1.40)
    sign = 1 if i % 2 == 0 else -1
    allocation = (
        0.75 * x[:, 0]
        - 0.51 * x[:, 1]
        + 0.44 * (2.0 * x[:, 2] - 1.0)
        + 0.56 * np.sin(x[:, 3])
        + 0.45 * x[:, 7]
    )
    e = 0.08 + 0.84 * expit(logit(f) + gen.uniform(0.7, 1.65) * allocation)
    # A qualitative contrast with a pure three-way term and a smooth main term.
    theta = (
        sign
        * log_or
        * (
            0.18
            + 0.71 * np.prod(2.0 * x[:, 8:11] - 1.0, axis=1)
            + 0.62 * np.tanh(x[:, 5])
        )
    )
    return Population(
        i, x, z, c, theta, e, gen.uniform(size=(2, limit)), log_or, sign, limit
    )


def risks(p, rate):
    if rate not in RATES:
        raise ValueError("unplanned incidence")
    offset = brentq(lambda t: expit(p.reference + t).mean() - rate, -80.0, 80.0)
    p0 = 0.35 * rate + 0.65 * expit(p.location + offset)
    return p0


def example(p, control, rate, law, policy, n):
    if (
        n < 32
        or n > p.limit
        or policy not in POLICIES
        or rate not in RATES
        or not (
            control.shape == p.location.shape
            and np.all((control > 0.0) & (control < 1.0))
        )
    ):
        raise ValueError("unplanned sample")
    if law == "common_difference":
        p1 = control + p.sign * 0.28 * rate
    elif law == "zero":
        p1 = control
    elif law == "common_odds":
        p1 = expit(logit(control) + p.sign * p.scale)
    elif law == "mixed_sign":
        p1 = expit(logit(control) + p.log_ratio)
    else:
        raise ValueError("unknown treatment response")
    if not np.all((p1 >= 0.0) & (p1 <= 1.0)):
        raise ValueError("invalid event probabilities")
    a = p.draws[0, :n] < (0.5 if policy == "randomized" else p.e[:n])
    y = p.draws[1, :n] < np.where(a, p1[:n], control[:n])
    s = Study(p.x[:n], a, y, p.x[p.limit :], "binary")
    truth = np.column_stack((control[p.limit :], p1[p.limit :]))
    label = {
        "block": p.index,
        "n": n,
        "rate": rate,
        "law": law,
        "policy": policy,
        "family": p.index % 3,
        "sign": p.sign,
        "control": float(truth[:, 0].mean()),
        "treated": float(truth[:, 1].mean()),
        "effect_sd": float(np.diff(truth, axis=1).std()),
        "count": int(y.sum()),
        "exposed": int(a.sum()),
    }
    return Example(s, truth, 1.0, label)
