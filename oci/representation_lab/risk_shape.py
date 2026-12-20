"""Binary contrast profiles learned from cross-fitted factual residuals.

The model only modifies the component explained by the midpoint of the
two predictions. No clinical labels, assignment law or nominal effect type
enter the model. All means and optional location corrections use anchors.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.special import softmax

from oci.estimator_lab import adaptive, adjustment, network

FAMILIES = ("additive", "odds", "relative", "complement")


def profiles(midpoint, grid, family):
    """Arm difference as a function of a risk midpoint and link parameter.

    For odds and risk ratios k = tanh(log ratio / 2). Complement uses
    the reversed ratio of non-event chances, so positive k raises risk.
    An infeasible midpoint is moved to the nearest feasible one.
    """
    z = np.asarray(midpoint, float)
    par = np.asarray(grid, float)
    if (
        any(t.ndim != 1 or not len(t) or not np.isfinite(t).all() for t in (par, z))
        or z.min() < 0
        or z.max() > 1
        or np.max(np.abs(par)) > 1.0
    ):
        raise ValueError("expected probabilities and parameters in [-1, 1]")
    z = z[:, None]
    k = par[None, :]
    if family == "additive":
        return np.broadcast_to(k, (len(z), len(par)))
    if family == "odds":
        variance = z * (1 - z)
        return 4 * k * variance / (1 + np.sqrt(np.maximum(0, 1 - 4 * k * k * variance)))
    if family in ("relative", "complement"):
        x = z if family == "relative" else 1 - z
        return 2 * k * np.minimum(x, 1 / (1 + abs(k)))
    raise ValueError("unknown effect family")


@dataclass(frozen=True)
class Shape:
    grid: np.ndarray
    mass: np.ndarray

    def predict(self, midpoint):
        return np.column_stack(
            [
                profiles(midpoint, self.grid, f) @ m
                for f, m in zip(FAMILIES, self.mass, strict=True)
            ]
        ).sum(axis=1)


def fit(midpoint, r, u, *, steps=257, sd=0.16):
    """Generalized Bayes rule for the R loss, with a common average-effect prior.

    The scale is a working residual variance. No fitted probability here
    is a posterior probability that a link is clinically correct.
    """
    z = np.asarray(midpoint, float)
    r = np.asarray(r, float)
    u = np.asarray(u, float)
    if (
        z.ndim != 1
        or len(z) < 2
        or r.shape != z.shape
        or u.shape != z.shape
        or steps < 17
        or steps % 2 != 1
        or not np.isfinite(sd)
        or sd <= 0
        or not np.isfinite(r).all()
        or not np.isfinite(u).all()
        or r @ r < 1e-8
    ):
        raise ValueError("invalid factual residuals or grid")
    grid = np.linspace(-1.0, 1.0, steps)
    noise = u - r * ((r @ u) / (r @ r))
    variance = max(0.015, float(np.mean(noise**2)))
    likelihood = []
    for family in FAMILIES:
        delta = profiles(z, grid, family)
        # Equally probable families. Within each, integrate with respect
        # to *average absolute-scale risk difference* on its feasible range.
        mean = delta.mean(axis=0)
        width = 0.5 * (np.r_[mean[1:], mean[-1]] - np.r_[mean[0], mean[:-1]])
        if np.any(width < -1e-10):
            raise ArithmeticError("expected a monotone contrast")
        prior = np.maximum(0, width) * np.exp(-0.5 * (mean / sd) ** 2)
        if prior.sum() < 1e-12:
            prior[:] = 0
            prior[steps // 2] = 1
        with np.errstate(divide="ignore"):
            offset = np.log(prior / prior.sum())
        score = (r * u) @ delta - 0.5 * (r * r) @ (delta * delta)
        likelihood.append(offset + score / variance)
    return Shape(grid, softmax(np.array(likelihood), axis=None))


def bind(midpoint, difference, n, target):
    """Constrain absolute risks while preserving both anchor means.

    First find a common shift of the differences. If their spread would
    force the midpoint above or below its target, shrink towards the mean
    just enough for feasibility. Last, shift and truncate the midpoint.
    """
    z, d, t = [np.asarray(x, float) for x in (midpoint, difference, target)]
    if (
        z.ndim != 1
        or z.shape != d.shape
        or t.shape != (2,)
        or not 1 <= n <= len(z)
        or not all(np.isfinite(x).all() for x in (z, d, t))
        or t.min() < 0
        or t.max() > 1
    ):
        raise ValueError("invalid anchors or target")
    mean = t.mean()
    effect = t[1] - t[0]

    def shift(x, low, high, goal):
        left = -np.abs(x[:n]).max() - 2
        right = -left
        for _ in range(56):
            center = (left + right) / 2
            if np.clip(x[:n] + center, low[:n], high[:n]).mean() < goal:
                left = center
            else:
                right = center
        return np.clip(x + (left + right) / 2, low, high)

    d = shift(d, -np.ones(len(d)), np.ones(len(d)), effect)
    available = 2 * min(mean, 1 - mean)
    if np.mean(np.abs(d[:n])) > available + 1e-12:
        lo, hi = 0.0, 1.0
        for _ in range(54):
            share = (lo + hi) / 2
            if np.mean(abs(effect + share * (d[:n] - effect))) > available + 1e-13:
                hi = share
            else:
                lo = share
        d = effect + lo * (d - effect)
    lower = 0.5 * np.abs(d)
    z = shift(z, lower, 1 - lower, mean)
    bounded = (z[:, None] + d[:, None] * np.array([-0.5, 0.5])).clip(0, 1)
    if not np.allclose(bounded[:n].mean(0), t, atol=1e-9, rtol=0):
        raise ArithmeticError("failed to preserve arm means")
    return bounded


def decompose(z, d, n, *, penalty=0.25):
    """Project just the contrast predictable from linear and curved risk."""
    x = np.column_stack([z, z * (1 - z)])
    x -= x[:n].mean(0)
    y = d - d[:n].mean()
    b = np.linalg.solve(x[:n].T @ x[:n] + penalty * np.eye(2), x[:n].T @ y[:n])
    return x @ b, y - x @ b


def repair(raw, n, shape):
    if (
        raw.ndim != 2
        or raw.shape[1] != 2
        or not 1 <= n < len(raw)
        or not np.isfinite(raw).all()
    ):
        raise ValueError("expected anchors followed by predictions")
    baseline = raw.clip(0, 1)
    target = baseline[:n].mean(0)
    z = raw.mean(axis=1).clip(0, 1)
    d = raw[:, 1] - raw[:, 0]
    _, other = decompose(z, d, n)
    part = shape.predict(z)
    trial = {
        "constant": np.full_like(d, target[1] - target[0]),
        "bounded": d,
        "profile": part,
        "separated": other + part,
    }
    answers = {name: bind(z, t, n, target) for name, t in trial.items()}
    answers["reference"] = baseline
    answers["half"] = (baseline + answers["separated"]) / 2
    return {k: v[n:] for k, v in answers.items()}


def predict(study, model):
    """Factual-only entry point. The baseline is the frozen binary hybrid."""
    if study.outcome != "binary" or str(model["format"]) != "arm_mixer_v2":
        raise ValueError("requires a binary study and second generation weights")
    bank = adaptive.candidates(study)
    w = network.channel_weights(bank.features, model)
    extended = replace(bank, output=np.concatenate([bank.anchors, bank.output], axis=0))
    values = np.einsum("nck,ck->nc", extended.design(), w)
    raw = values[:, :2].sum(axis=1)[:, None] + values[:, 2:].sum(axis=1)[
        :, None
    ] * np.array([-0.5, 0.5])
    # Keep the production estimator untouched. Its existing three-way
    # cross-fit discards the patient-level residuals after combining.
    adj = adjustment.crossfit(study, study.y)
    z = adj.out_of_fold.mean(axis=1).clip(0, 1)
    shape = fit(z, adj.r, adj.u)
    outputs = repair(raw, len(bank.anchors), shape)
    if not np.allclose(
        outputs["reference"], network.combine(study, bank, w), rtol=0, atol=1e-12
    ):
        raise ArithmeticError("reference mismatch")
    return outputs, dict(zip(FAMILIES, shape.mass.sum(axis=1), strict=True))
