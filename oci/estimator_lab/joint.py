"""Two-arm shrinkage with an identity or logistic working mean function.

The logistic fit uses alternating reweighted least squares and single-effect
updates. For RMST this is a working link on a fraction of the horizon. No
hazard ratio model or proportional hazards assumption is involved.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit

from .candidates import make_library
from .pseudo import working_response
from .sparse import e_support, native, posterior_stats, update


@dataclass(frozen=True)
class Options:
    nonlinear: bool = False
    effect_odds: float = 0.25
    effect_scale: float = 0.78
    prior_precision: float = 15.0
    temper: float = 1.0
    sweeps: int = 4
    effects: int = 8


DEFAULT = Options()


def mean_prediction(lib, t, y, opt=DEFAULT):
    """Return an n_query x 2 matrix on the (normalized) outcome scale."""
    n = len(t)
    x = np.asfortranarray(lib.terms[:n])
    q = lib.terms[n:]
    p = x.shape[1]
    group = np.column_stack([1.0 - t, t])
    counts = group.sum(0)
    level = group.T @ y / counts
    center = y - group @ level
    scale = max(1.0e-6, np.std(center))
    linear = not opt.nonlinear
    if linear:
        mean = level.copy()
        prior = scale
    else:
        mean = logit((level.clip(0, 1) * counts + 0.5) / (counts + 1))
        prior = 1.8
    if not p:
        return np.broadcast_to(level, q.shape[:1] + (2,)).copy()
    mass = lib.prior.copy()
    strength = e_support(x, t)
    favor = 1.0 - np.exp(-(np.maximum(strength - np.sqrt(2 * np.log(1.0 / mass)), 0.0) ** 2))
    mass = 0.78 * mass + 0.22 * favor / max(1.0, favor.sum())
    background = 0.85 + (1.0 - mass.sum())
    # Clamp residual variance away from zero in small or nearly deterministic groups.
    floor = np.maximum(1.0e-10 * scale**2, scale**2 * np.array([0.08, 0.08]))
    gsum = np.zeros((n, opt.effects), order="F")
    beta = np.zeros((opt.effects, p, 2))
    # One response value and one expected variance per observed patient.
    for it in range(opt.sweeps):
        offset = gsum.sum(1)
        eta = offset + group @ mean
        if linear:
            var = group.T @ np.square(y - eta) / counts
            pooled = var @ counts / n
            var = (counts * var + 20.0 * pooled) / (counts + 20.0)
            w = group / np.maximum(var, np.maximum(floor, pooled * 0.35))
            work = y
        else:
            expected = expit(eta)
            variance = np.maximum(expected * (1.0 - expected), 0.035)
            w = group * variance[:, None]
            work = eta + np.clip((y - expected) / variance, -15.0, 15.0)
        mass_w = w.sum(0)
        means = (w.T @ x) / mass_w[:, None]
        x0 = np.asfortranarray(x - group @ means)
        info = (x0 * x0).T @ w
        post = posterior_stats(
            info / opt.temper, mass, prior, opt.effect_scale, opt.effect_odds == 0.0
        )
        if 0.0 < opt.effect_odds != 1.0:
            # Shared slopes have three prior scales, followed by the
            # modifier-specific alternatives in each of those groups.
            base = post[3]
            odds = np.full(len(base), float(opt.effect_odds))
            odds[:: len(base) // 3] = 1.0
            base += np.log(odds[:, None])
        residual = work - offset
        for k in range(opt.effects):
            residual += gsum[:, k]
            mv = w.T @ residual / mass_w
            score = x0.T @ (w * (residual - group @ mv)[:, None]) / opt.temper
            beta[k], _ = update(post, score, background)
            fitted = x @ beta[k]
            gsum[:, k] = (1.0 - t) * fitted[:, 0] + t * fitted[:, 1]
            residual -= gsum[:, k]
        mean = w.T @ residual / mass_w
        # Shift a noisy arm intercept toward a common level. In a logistic
        # fit use information (rather than the count) to downweight rare events.
        if opt.prior_precision > 0:
            multiplier = scale**2 if linear else 4.0
            change = (mean[1] - mean[0]) / (multiplier / opt.prior_precision + np.sum(1.0 / mass_w))
            mean += np.array([change, -change]) / mass_w
        if not linear:
            mean = np.clip(mean, -7.0, 7.0)
    eta = q @ beta.sum(0) + mean
    return eta if linear else expit(eta)


def variants(study, lib=None):
    y, _ = working_response(study)
    lib = make_library(study, y) if lib is None else lib
    configs = {
        "centered": Options(effect_odds=1.0, effect_scale=1.0, prior_precision=0.0),
        "moderate": Options(),
        "skeptical": Options(
            effect_odds=0.04, effect_scale=0.65, prior_precision=38.0, temper=1.18
        ),
        "common": Options(effect_odds=0.0, prior_precision=28.0),
    }
    if study.outcome != "continuous":
        configs.update(
            link=Options(nonlinear=True),
            careful=Options(
                nonlinear=True,
                effect_odds=0.04,
                effect_scale=0.65,
                prior_precision=38.0,
                temper=1.18,
            ),
            logcommon=Options(nonlinear=True, effect_odds=0.0, prior_precision=28.0),
        )
    return {
        name: native(study, mean_prediction(lib, study.a, y, cfg)) for name, cfg in configs.items()
    }
