"""An empirical shrinkage model for two factual arm regressions.

Adapt a sum of single-effect regressions to vector-valued slopes. An effect
component can be a shared risk predictor, a modifier, or both. Each update
averages over possible predictors and multiple prior scales.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Estimate:
    arms: np.ndarray
    probability: np.ndarray
    slopes: np.ndarray
    intercept: np.ndarray
    scale: np.ndarray
    evidence: np.ndarray


def patterns(scale, difference=1.0, common_only=False):
    """Components of a mixture of zero-centered normal distributions in two arms."""
    mix = []

    def add(mass, s0, s1, rho=1.0):
        mix.append([mass, s0 * s0, s1 * s1, s0 * s1 * rho])

    for u in [0.05, 0.18, 0.50]:
        add(0.69 / 3, u, u)
        if common_only:
            continue
        v = u * difference
        add(0.05 / 3, v, 0.0)
        add(0.05 / 3, 0.0, v)
        add(0.07 / 3, 0.5 * v, 0.5 * v, -1.0)
        for tau in [0.06, 0.23]:
            a2 = (0.5 * difference * tau) ** 2
            sd = np.sqrt(u * u + a2)
            add(0.14 / 6, sd, sd, (u * u - a2) / (u * u + a2))
    m = np.asarray(mix)
    return m[:, 0] / m[:, 0].sum(), m[:, 1:] * scale**2


def posterior_stats(info, base, scale, difference=1.0, common_only=False):
    """Posterior conditional covariance and determinant cost for each term."""
    w, cov = patterns(scale, difference, common_only)
    a, b, c = cov.T[:, :, None]
    i, j = info.T[None, :, :].transpose(1, 0, 2)
    cross = np.maximum(0, a * b - c * c)
    det = 1.0 + i * a + j * b + i * j * cross
    # (I + V diag(i,j))^-1 V works for singular V as well.
    V00 = (a + j * cross) / det
    V11 = (b + i * cross) / det
    V01 = c / det
    offset = np.log(w)[:, None] + np.log(base)[None, :] - 0.5 * np.log(det)
    return V00, V11, V01, offset


def update(stats, score, background):
    a, b, c, offset = stats
    x, y = score.T
    mx = x * a + y * c
    my = y * b + x * c
    logw = offset + 0.5 * (mx * x + my * y)
    m = max(0.0, logw.max(initial=0.0))
    w = np.exp(logw - m)
    w /= w.sum() + background * np.exp(-m)
    return np.column_stack([np.sum(mx * w, axis=0), np.sum(my * w, axis=0)]), w.sum(0)


def e_support(values, t):
    """Limited boost to adjustment for a strong predictor of prescribing."""
    v = t - t.mean()
    evidence = abs(values.T @ v) / np.maximum(1.0e-8, np.linalg.norm(v))
    return evidence


def fit(
    library,
    t,
    response,
    *,
    sweeps=4,
    effects=7,
    difference=1.0,
    common_only=False,
    adjust=True,
    odds=1.0,
    shrink=0.0,
):
    n = len(t)
    x = library.terms[:n]
    p = x.shape[1]
    X = library.terms[n:]
    groups = np.column_stack([1 - t, t])
    size = groups.sum(0)
    mean = groups.T @ response / size
    avg = groups.T @ x / size[:, None]
    dy = response - groups @ mean
    pooled = max(1.0e-6, np.sqrt(np.mean(dy**2)))
    centered = np.asfortranarray(x - groups @ avg)
    info = (centered * centered).T @ groups
    # The outcome and prescription sample are used only inside the context.
    evidence = e_support(x, t)
    mass = library.prior.copy()
    if adjust and p:
        support = 1.0 - np.exp(-(np.maximum(evidence - np.sqrt(2 * np.log(1.0 / mass)), 0.0) ** 2))
        mass = 0.78 * mass + 0.22 * support / max(support.sum(), 1.0)
    mass *= odds
    background = 0.85 + max(0.0, odds - mass.sum())
    residual = dy.copy()
    beta = np.zeros((effects, p, 2))
    partial = np.zeros((n, effects), order="F")
    prob = np.zeros((effects, p))
    var = np.maximum((dy**2) @ groups / size, pooled**2 * 0.20)
    if p:
        for sweep in range(sweeps):
            if sweep:
                var = (residual**2) @ groups / size
                var = np.maximum(var, np.maximum(pooled**2 * 0.025, 0.22 * var.mean()))
            stats = posterior_stats(info / var, mass, pooled, difference, common_only)
            for h in range(effects):
                residual += partial[:, h]
                score = centered.T @ (groups * residual[:, None]) / var
                beta[h], prob[h] = update(stats, score, background)
                b = beta[h]
                values = centered @ b
                partial[:, h] = (1.0 - t) * values[:, 0] + t * values[:, 1]
                residual -= partial[:, h]
    slopes = beta.sum(axis=0)
    intercept = mean - np.sum(avg * slopes.T, axis=1)
    if shrink > 0:
        # An optional weak prior on the overall difference, centered on no effect.
        u = intercept[1] - intercept[0]
        v = np.sum(var / size)
        frac = v / (v + (pooled / shrink) ** 2)
        intercept = intercept + u * frac * np.array([size[1], -size[0]]) / n
    return Estimate(
        X @ slopes + intercept,
        1.0 - np.prod(1.0 - prob, axis=0),
        slopes,
        intercept,
        np.sqrt(var),
        evidence,
    )


def native(study, means):
    if study.outcome == "continuous":
        return means
    return means.clip(0.0, 1.0) * study.unit


def variants(study, **opts):
    from .candidates import make_library
    from .pseudo import working_response

    y, _ = working_response(study)
    lib = make_library(study, y, **opts)
    configs = {
        "sparse": {},
        "shared": {"common_only": True},
        "agnostic": {"adjust": False},
        "shrunk": {"shrink": 5.0, "odds": 0.45},
        "diffuse": {"odds": 2.5, "difference": 1.35},
    }
    return {
        name: native(study, fit(lib, study.a, y, **kwargs).arms) for name, kwargs in configs.items()
    }
