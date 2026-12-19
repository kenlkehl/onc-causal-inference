"""Nuisance models fitted using observed assignments and outcomes in separate folds."""

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedKFold

from .candidates import make_library
from .joint import Options, mean_prediction
from .orthogonal import regress
from .pseudo import working_response


@dataclass
class Adjustment:
    r: np.ndarray
    u: np.ndarray
    out_of_fold: np.ndarray
    assignment: np.ndarray
    response: np.ndarray
    target: np.ndarray
    diagnostics: np.ndarray


def crossfit(study, y, folds=3):
    """Keep all supervised candidate selection on the nuisance training side.

    Conditional RMST signals for the final fit come from the caller. In each
    preliminary arm regression we recompute a simpler arm-specific working
    response entirely within its training fold.
    """
    n = study.n
    e = np.empty(n)
    mu = np.empty((n, 2))
    for train, hold in StratifiedKFold(folds, shuffle=True, random_state=5012).split(
        study.x, study.a
    ):
        s = study.split(train, hold)
        response, _ = working_response(s)
        lib = make_library(s, response, order=2, limit=24)
        e[hold] = regress(lib.terms, s.a, lib.prior, group=lib.block).clip(0.035, 0.965)
        cfg = Options(
            nonlinear=study.outcome != "continuous",
            effect_odds=0.35,
            prior_precision=18,
            sweeps=3,
            effects=8,
        )
        mu[hold] = mean_prediction(lib, s.a, response, cfg)
    group = np.column_stack([1.0 - study.a, study.a])
    p = np.column_stack([1.0 - e, e])
    m = (mu * p).sum(1)
    r = study.a - e
    u = y - m
    # Self-normalized inverse weights. These individual one-arm residuals
    # are a correction for the mean, never observed individual effects.
    wt = group / p
    wt /= wt.mean(0)
    corrections = (y[:, None] - mu) * wt
    shift = corrections.mean(0)
    target = mu.mean(0) + shift
    unit = max(y.std(), 1.0e-6)
    se = (corrections[:, 1] - corrections[:, 0]).std() / np.sqrt(n)
    stats = np.r_[
        min(np.mean(e < 0.08), np.mean(e > 0.92)),
        np.mean((e < 0.08) | (e > 0.92)),
        np.max(wt),
        np.min(1.0 / np.mean(wt**2, axis=0)),
        np.max(abs(shift)) / unit,
        abs(shift[1] - shift[0]) / unit,
        se / unit,
        np.sqrt(np.mean((u - r * (mu[:, 1] - mu[:, 0])) ** 2)) / unit,
    ]
    return Adjustment(r, u, mu, e, m, target, stats)


def common_ridge(lib, a, y):
    """Joint dense main effects before a sparse fit to the residual.

    The intercept and treatment main effect are unpenalized in the shared
    fit. Generalized cross-validation chooses a single nuisance ridge
    penalty. A second regression adds nonlinear features and interactions.
    """
    n = len(y)
    d = lib.scanned[0]
    x = lib.terms[:, :d]
    if d == 0:
        return mean_prediction(lib, a, y, Options(sweeps=3))
    g = np.column_stack([1.0 - a, a])
    size = g.sum(0)
    z = x[:n] - g @ (g.T @ x[:n] / size[:, None])
    eps = y - g @ (g.T @ y / size)
    gram = z.T @ z
    values, U = np.linalg.eigh(gram)
    values = np.maximum(values, 0.0)
    score = U.T @ (z.T @ eps)
    penalty = n * np.logspace(-3.0, 2.0, 14)
    denom = values[:, None] + penalty
    df = np.sum(values[:, None] / denom, axis=0) + 2
    cost = np.sum(((values[:, None] + 2.0 * penalty) * score[:, None] ** 2) / denom**2, axis=0)
    mse = np.maximum(0.0, eps @ eps - cost) / np.maximum(1.0, n - df) ** 2
    i = mse.argmin()
    beta = U @ (score / denom[:, i])
    dense = x @ beta
    residual = y - dense[:n]
    extra = mean_prediction(
        lib, a, residual, Options(sweeps=3, effects=7, prior_precision=16.0, effect_odds=0.4)
    )
    return extra + dense[n:, None]
