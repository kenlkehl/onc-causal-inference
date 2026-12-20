"""Symmetric recalibration of the overall binary event rate.

These are in-sample intercept fits. Agreement with a marginal event count
is insufficient for causal identification or calibration within subgroups.
"""

from dataclasses import replace

import numpy as np
from scipy.special import expit, logit

from oci.estimator_lab import network

METHODS = (
    "baseline",
    "boundary",
    "log_odds",
    "probability",
    "band",
    "arm_odds",
    "pooled",
    "by_arm",
)


def smooth(n, k):
    """Posterior mean for an exchangeable Bernoulli working sample."""
    return (k + 0.5) / (n + 1.0)


def calibrator(observed, target, link, *, n):
    """Learn one increasing map from predictions in the estimation sample."""
    if (
        link not in ("log_odds", "probability")
        or not 0.0 < target < 1.0
        or n < 1
        or observed.shape != (n,)
        or not np.all((observed >= 0.0) & (observed <= 1.0))
    ):
        raise ValueError("invalid empirical margin")
    if link == "log_odds":
        # A finite boundary inset decreasing faster than one event per sample.
        eps = max(np.finfo(float).eps, 0.5 / (n + 1.0) ** 2)

        def forward(x):
            return logit(np.clip(x, eps, 1.0 - eps))

        inverse = expit
    else:

        def forward(x):
            return x

        def inverse(z):
            return np.clip(z, 0.0, 1.0)

    z = forward(observed)
    aim = float(logit(target)) if link == "log_odds" else target
    lo = aim - z.max()
    hi = aim - z.min()
    for _ in range(58):
        middle = 0.5 * (lo + hi)
        if inverse(z + middle).mean() < target:
            lo = middle
        else:
            hi = middle
    shift = 0.5 * (lo + hi)

    def adjust(x):
        return inverse(forward(x) + shift)

    if abs(adjust(observed).mean() - target) > 5.0e-12:
        raise ArithmeticError("margin fit failed")
    return adjust


def alternatives(arms, assignment, y):
    """Calibrate with only assigned-arm forecasts of patients with observations.

    The first n rows are forecasts on the context people, in order. Later
    rows are new patients and never enter intercept estimation.
    """
    a = np.asarray(assignment)
    n = len(a)
    x = np.asarray(arms, dtype=float)
    y = np.asarray(y)
    if (
        a.shape != (n,)
        or set(a) != {0.0, 1.0}
        or y.shape != (n,)
        or not np.isin(y, [0.0, 1.0]).all()
        or x.ndim != 2
        or x.shape[1] != 2
        or len(x) <= n
        or not np.all((x >= 0.0) & (x <= 1.0))
    ):
        raise ValueError("binary observations and two predictions required")
    obs = x[np.arange(n), a.astype(int)]
    new = x[n:]
    k = int(y.sum())
    goal = smooth(n, k)
    rate = float(obs.mean())
    half = 2.0 * np.sqrt(goal * (1.0 - goal) / (n + 2.0))
    shared = calibrator(obs, goal, "log_odds", n=n)(new)
    linear = calibrator(obs, goal, "probability", n=n)(new)
    bound = new if abs(rate - goal) <= half else shared
    split = np.empty_like(new)
    constant = np.empty_like(new)
    for j in range(2):
        use = a == j
        count = int(use.sum())
        mean = smooth(count, int(y[use].sum()))
        split[:, j] = calibrator(obs[use], mean, "log_odds", n=count)(new[:, j])
        constant[:, j] = mean
    result = {
        "baseline": new,
        "boundary": np.full_like(new, goal) if k in (0, n) else new,
        "log_odds": shared,
        "probability": linear,
        "band": bound,
        "arm_odds": split,
        "pooled": np.full_like(new, goal),
        "by_arm": constant,
    }
    info = {
        "events": k,
        "reported": float(obs.sum()),
        "center": n * goal,
        "bandwidth": float(n * half),
        "shifted": int(abs(rate - goal) > half),
        "tail_count": int(min(k, n - k)),
    }
    return result, info


def predict(study, model):
    """Reuse the unmodified learner, also requesting in-sample fitted values."""
    if study.outcome != "binary":
        raise ValueError("requires a binary endpoint")
    fitted = replace(study, query=np.vstack([study.x, study.query]))
    res = network.predict(fitted, model)
    both = np.column_stack([res["mu0"], res["mu1"]])
    return alternatives(both, study.a, study.y)
