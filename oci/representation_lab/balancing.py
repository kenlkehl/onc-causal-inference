"""Nonnegative weights for correcting errors in study-average arm predictions.

This is a separate experiment. The frozen estimator does not call it.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold

from oci.estimator_lab.candidates import labels, make_library
from oci.estimator_lab.censor import conditional
from oci.estimator_lab.joint import Options, mean_prediction
from oci.estimator_lab.orthogonal import regress
from oci.estimator_lab.pseudo import working_response


def simplex(v):
    """Euclidean projection onto the nonnegative vectors of mean one."""
    if v.ndim != 1 or not len(v) or not np.isfinite(v).all():
        raise ValueError("expected a finite nonempty vector")
    z = np.asarray(v, dtype=np.float64) - v.max()
    order = np.sort(z)[::-1]
    target = (np.cumsum(order) - len(v)) / np.arange(1, len(v) + 1)
    ix = np.flatnonzero(order > target)[-1]
    return np.maximum(0, z - target[ix])


def moment(beta, x, q):
    """Dual loss for columns centered at the *target* feature means."""
    move = x @ beta
    z = simplex(q + move)
    loss = 0.5 * (beta @ beta) + (z @ move - 0.5 * ((z - q) @ (z - q))) / len(q)
    return loss, beta + x.T @ z / len(q), z


@dataclass(frozen=True)
class Weights:
    values: np.ndarray
    effective: float
    imbalance: float
    loss: float
    error: float


def calibrate(features, target, radius, reference=None):
    """Optimize a conditional risk bound under an ellipsoidal residual model.

    The objective is distance squared from reference weights (default uniform)
    plus radius squared times squared feature imbalance. The intercept is
    constrained exactly. A unit of radius is a residual standard deviation.
    """
    d = np.asarray(features, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if (
        d.ndim != 2
        or target.shape != (d.shape[1],)
        or not len(d)
        or not np.isfinite(d).all()
        or not np.isfinite(target).all()
        or not np.isfinite(radius)
        or radius < 0
    ):
        raise ValueError("expected finite measurements, target, and nonnegative radius")
    n = len(d)
    w = np.ones(n) if reference is None else np.asarray(reference, dtype=np.float64)
    if (
        w.shape != (n,)
        or not np.isfinite(w).all()
        or (w < 0).any()
        or not w.sum() > 0.0
    ):
        raise ValueError("invalid reference weights")
    q = w / w.mean()
    x = (d - target) * (radius * np.sqrt(n))
    beta = np.zeros(d.shape[1])
    if d.shape[1] and radius:
        result = minimize(
            lambda v: moment(v, x, q)[:2],
            beta,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 300, "ftol": 1.0e-15, "gtol": 5.0e-10, "maxls": 40},
        )
        beta = result.x
    _, res, z = moment(beta, x, q)
    err = np.linalg.norm(res)
    if not np.isfinite(err) or err > 2.0e-5 or abs(z.mean() - 1.0) > 1.0e-8:
        raise ArithmeticError(f"residual-weight optimization failed, dual error {err}")
    values = z / n
    mismatch = values @ d - target
    deviation = values - q / n
    return Weights(
        values,
        1.0 / (values @ values),
        np.linalg.norm(mismatch),
        deviation @ deviation + radius**2 * (mismatch @ mismatch),
        err,
    )


def scaled(x):
    """Keep constant columns at zero, with no contribution to imbalance."""
    centered = x - x.mean(0)
    sd = np.sqrt(np.mean(centered**2, axis=0))
    return centered / np.maximum(1.0e-6, sd)


def attributes(lib, a, response, mu, p):
    """Group scales are fixed in advance, with no use of a held outcome.

    Use the fitted prognosis and assignment as three high-priority directions.
    Keep the remaining terms, including nonlinear features, in the criterion.
    Weight some directions by how strongly they predicted *both* assignment
    and outcomes in the other folds.
    """
    n = len(a)
    scores = lib.terms[:n].T @ labels(a, response)
    joint = np.minimum(np.abs(scores[:, 0]), np.abs(scores[:, 1:3]).max(1))
    attention = np.minimum(joint, 12.0) ** 2
    if not attention.sum():
        attention = np.ones_like(attention)
    weights = (0.3 / max(1, len(attention))) + (
        0.3 * attention / max(1.0e-12, attention.sum())
    )
    return np.column_stack(
        (
            scaled(np.column_stack((mu, p))) * np.sqrt(0.4 / 3),
            scaled(lib.terms[n:]) * np.sqrt(weights),
        )
    )


@dataclass(frozen=True)
class Fold:
    rows: np.ndarray
    mu: np.ndarray
    p: np.ndarray
    features: np.ndarray


def held_fold(study, train, held):
    """Every fitted quantity for a given fold excludes its responses."""
    sub = study.split(train, held)
    y, _ = working_response(sub)
    lib = make_library(sub, y, order=2, limit=24)
    p = regress(lib.terms, sub.a, lib.prior, group=lib.block).clip(0.035, 0.965)
    cfg = Options(
        nonlinear=study.outcome != "continuous",
        effect_odds=0.35,
        prior_precision=18,
        sweeps=3,
        effects=8,
    )
    mu = mean_prediction(lib, sub.a, y, cfg)
    return Fold(held, mu, p, attributes(lib, sub.a, y, mu, p))


def _fold(arm, y, fold, *, radius=0.50):
    """Estimate held-population mean outcomes from observed residuals."""
    if (
        arm.shape != fold.p.shape
        or y.shape != fold.p.shape
        or not np.isfinite(y).all()
        or not np.isin(arm, [0, 1]).all()
        or not np.isfinite(fold.p).all()
        or np.any((fold.p <= 0) | (fold.p >= 1))
    ):
        raise ValueError("invalid factual responses or assignments")
    result = {}
    stats = {}
    weights = {"regression": np.zeros_like(fold.mu)}
    target = fold.features.mean(0)
    for a in range(2):
        ix = arm == a
        if not ix.any():
            raise ValueError("an arm is absent from a held fold")
        residual = y[ix] - fold.mu[ix, a]
        pr = fold.p[ix] if a == 1 else 1.0 - fold.p[ix]
        center = fold.mu[:, a].mean()
        result.setdefault("regression", np.zeros(2))[a] = center
        for key, scale, anchor in [
            ("equal", 0.0, None),
            ("inverse", 0.0, 1.0 / pr),
            ("balance", radius, None),
            ("tilt", radius, 1.0 / pr),
        ]:
            info = calibrate(fold.features[ix], target, scale, anchor)
            result.setdefault(key, np.zeros(2))[a] = center + info.values @ residual
            weights.setdefault(key, np.zeros_like(fold.mu))[ix, a] = info.values
            stats[f"{key}_{a}_ess"] = info.effective / len(residual)
            stats[f"{key}_{a}_gap"] = info.imbalance
            stats[f"{key}_{a}_max"] = info.values.max() * len(residual)
    return result, stats, weights


def fold_targets(arm, y, fold, *, radius=0.50):
    result, stats, _ = _fold(arm, y, fold, radius=radius)
    return result, stats


@dataclass(frozen=True)
class Estimate:
    levels: dict
    diagnostics: dict
    predictions: np.ndarray
    responses: np.ndarray
    weights: dict


def estimate(study):
    """Context-population estimands. The query population never enters."""
    if min(np.bincount(study.a.astype(int))) < 6:
        raise ValueError("need six observations per arm to cross-fit")
    # Match the censoring-model folds so each held response uses nuisance
    # parameters from the same two complementary folds.
    if study.outcome == "rmst":
        follow = conditional(study)
        if not all(follow.support):
            raise ValueError("unsupported horizon")
        y = follow.signal
        seed = 207734
    else:
        y = study.y
        seed = 5012
    splits = StratifiedKFold(3, shuffle=True, random_state=seed)
    combined = {}
    diagnostics = {}
    estimates = np.zeros((study.n, 2))
    weights = {}
    for train, test in splits.split(study.x, study.a):
        fold = held_fold(study, train, test)
        results, stats, influence = _fold(study.a[test], y[test], fold)
        estimates[test] = fold.mu * study.unit
        for k, v in influence.items():
            weights.setdefault(k, np.zeros_like(estimates))[test] = v * (
                len(test) / study.n
            )
        for k, v in results.items():
            combined.setdefault(k, np.zeros(2))[:] += v * (
                len(test) * study.unit / study.n
            )
        for k, v in stats.items():
            diagnostics[k] = diagnostics.get(k, 0.0) + v * len(test) / study.n
    return Estimate(combined, diagnostics, estimates, y * study.unit, weights)


def targets(study):
    fits = estimate(study)
    return fits.levels, fits.diagnostics
