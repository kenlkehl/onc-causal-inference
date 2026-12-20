"""Estimate both risks in a randomized trial with an uncertain representation.

Learn the level and the treatment contrast separately. An inexpensive,
shrunken baseline fit is justified here by low dimension and randomization.
There is no defense in this module against treatment by indication.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from . import ambiguity, guided
from . import uncertain_axes as axes


def fit(x, a, y):
    """Additive prognostic trend, with separate intercepts for the two arms."""
    design = x.copy()
    outcome = y.copy()
    for k in (0, 1):
        mask = a == k
        if mask.sum() < 3:
            raise ValueError("insufficient subjects per arm")
        design[mask] -= x[mask].mean(0)
        outcome[mask] -= y[mask].mean()
    n, d = design.shape
    if n <= d + 2:
        raise ValueError("insufficient observations")
    gram = design.T @ design
    beta = np.linalg.solve(gram + 1.0e-5 * n * np.eye(d), design.T @ outcome)
    trend = design @ beta
    rss = np.sum((outcome - trend) ** 2)
    amount = trend @ trend
    noise = max(0, d - 2) * rss / (n - d - 2)
    shrink = max(0.0, 1.0 - noise / max(amount, 1.0e-12))
    return beta * shrink


@dataclass(frozen=True)
class Trend:
    mean: np.ndarray
    level: np.ndarray
    residual: np.ndarray


def trend(study, *, folds=4):
    """Estimate regression-adjusted arm means and out-of-fold residuals."""
    x, a, y = study.x, study.a, study.y
    if (
        study.outcome != "binary"
        or min(study.n, x.shape[1]) < 3
        or not np.isfinite(x).all()
        or not np.isfinite(study.query).all()
        or not 2 <= folds <= len(x)
    ):
        raise ValueError("expected a complete randomized binary study")
    # Split by a permutation of row numbers only. The preliminary
    # prediction for row i has no dependence on y[i].
    part = np.random.default_rng(736033).permutation(len(a)) % folds
    nuisance = np.zeros(study.n)
    for k in range(folds):
        other = part != k
        coeff = fit(x[other], a[other], y[other])
        nuisance[~other] = (x[~other] - x[other].mean(0)) @ coeff
    anchor = np.array([(y - nuisance)[a == k].mean() for k in [0, 1]])
    r = y - nuisance - anchor[a.astype(int)]
    # Use training rows to center the query baseline. No centering
    # across the set of new patients.
    level = (study.query - x.mean(0)) @ fit(x, a, y)
    return Trend(anchor, level, r)


def estimate(study, pairs, *, grids=(1, 4, 8), device="cpu"):
    """Integrated single-product model of residual effects up to third order."""
    nuisance = trend(study)
    n = study.n
    p = study.a.mean()
    residual = study.a - p
    weight = residual**2
    score = residual * nuisance.residual
    z = axes.unit(np.vstack([study.x, study.query]), n)
    continuous = axes.posterior(
        axes.unit(np.clip(z, -2.5, 2.5), n), score, weight, device
    )
    mu = nuisance.mean + nuisance.level[:, None]
    values = {"common": mu.clip(0.0, 1.0)}
    for q in grids:
        grid = ambiguity.Grid.fit(z.shape[1], pairs, q)
        signs = grid.signs(z, n)
        pieces = [
            ambiguity.angular(grid, signs, score, weight, d, device=device)
            for d in (1, 2, 3)
        ]
        alt = guided.mix(pieces, [0.25, 0.4, 0.35])
        fit = guided.mix([continuous, alt], [0.5, 0.5])
        tau = expit(fit.evidence - np.log(4.0)) * (fit.delta[n:] - fit.delta[:n].mean())
        values[f"q{q}"] = (mu + tau[:, None] * np.array([-p, 1.0 - p])).clip(0.0, 1.0)
    return values
