"""A shared regression of honest outcome errors on patterns of assignment.

The assignment search is conditional on the study covariates and realized
treatments. Only the study can select columns and determine transformations.
The first-stage forecasts use separate patients from their own evaluation.
"""

from dataclasses import dataclass
from math import sqrt

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.model_selection import KFold

from . import residual_projection as proj
from . import treatment_cells as cells

METHODS = (
    "reference",
    "folds",
    "balanced",
    "linear",
    "shared",
    "calibrated",
    "increment",
)
FOLDS = 3
FOLD_SEED = 353741


def chart(x, q):
    """Return ranks, bins and missing flags using only the context as reference.

    Missing measurements in a new patient map to the dedicated category if
    observed in the study. Otherwise use the middle of the empirical range.
    """
    x, q = np.asarray(x, float), np.asarray(q, float)
    if (
        q.ndim != 2
        or x.ndim != 2
        or not len(q)
        or x.shape[1] != q.shape[1]
        or np.isinf(q).any()
    ):
        raise ValueError("mismatched design")
    observed = cells.encode(x)
    f = np.full_like(q, 0.5)
    for j in range(x.shape[1]):
        z = np.sort(x[~observed.missing[:, j], j])
        r = np.isfinite(q[:, j])
        if not len(z):
            continue
        v = q[r, j]
        i = z.searchsorted(v, "left")
        k = z.searchsorted(v, "right")
        f[r, j] = ((i + k) / (2.0 * len(z))).clip(0.0, np.nextafter(1.0, 0.0))
    missing = (~np.isfinite(q) & observed.missing.any(0)) | observed.missing.all(0)
    bins = np.floor((cells.LEVELS - observed.missing.any(0)) * f)
    query = cells.Attributes(
        np.where(missing, cells.LEVELS - 1, bins).astype(int), f, missing
    )
    return observed, query


def joint_features(x, q, choice):
    observed, query = chart(x, q)
    nan = observed.missing.any(0)
    n = len(x)
    whole = cells.Attributes(
        *(
            np.vstack((getattr(observed, name), getattr(query, name)))
            for name in ("cells", "ranks", "missing")
        )
    )
    z = np.column_stack([whole.ranks, whole.missing[:, nan]])
    z -= z[:n].mean(0)
    z = z[:, np.any(z[:n] != 0, axis=0)]
    z /= np.maximum(0.12, z[:n].std(0)) * sqrt(2.0 * max(1, z.shape[1]))
    blocks = [z]
    for subset in choice.proposals:
        if subset.probability < 1.0e-6:
            continue
        h = cells.pattern(whole, subset.indices, False)
        t = cells.pattern(whole, subset.indices, True)
        gain = sqrt(n / np.sum(t[:n] ** 2))
        scale = sqrt(subset.probability / 16.0)
        blocks.extend([scale * h, (scale * gain) * t])
    return z, np.column_stack(blocks)


def centered(group, v):
    """Remove arm means. Also return them in control, treated order."""
    loc = group.T @ v
    loc /= group.sum(0).reshape((2,) + (1,) * (v.ndim - 1))
    return v - group @ loc, loc


@dataclass(frozen=True)
class Regression:
    # After eliminating the nuisance coefficients the objective is
    # loss(0) - 2 * beta * score + beta**2 * information.
    result: np.ndarray
    fixed: np.ndarray
    slope: float
    score: float
    information: float


def regress(u, a, y, held, new):
    """Penalize the common prognostic correction, never the two intercepts.

    The contrast coefficient is constrained to [0, 1]. With a constant
    proposed contrast the arm intercepts already span it. Use zero then.
    The first n rows of u are the observed patients, in prediction order.
    """
    a = cells.allocation(a, len(y))
    n = len(a)
    if (
        u.ndim != 2
        or u.shape[0] != n + len(new)
        or y.shape != (n,)
        or held.shape != (n, 2)
        or new.shape != (len(new), 2)
        or not all(np.isfinite(v).all() for v in [u, y, held, new])
    ):
        raise ValueError("invalid regression data")
    group = np.column_stack((1.0 - a, a))
    x, offset = centered(group, u[:n])
    base = held.mean(1)
    diff = held[:, 1] - held[:, 0]
    b, shift = centered(group, np.column_stack((y - base, (a - 0.5) * diff)))
    if x.shape[1]:
        beta = cho_solve(cho_factor(x.T @ x + np.eye(x.shape[1])), x.T @ b)
    else:
        beta = np.empty((0, 2))
    residual = b - x @ beta
    # This is the ridge profile objective, including the penalty.
    cross = residual.T @ residual + beta.T @ beta
    info = float(cross[1, 1])
    score = float(cross[0, 1])
    slope = (
        float(np.clip(score / info, 0.0, 1.0))
        if info > np.finfo(float).eps * max(np.finfo(float).tiny, float(cross[0, 0]))
        else 0.0
    )
    intercept = shift - offset @ beta
    loc = u[n:] @ beta
    at_zero = new.mean(1, keepdims=True) + loc[:, 0, None] + intercept[:, 0]
    at_one = new + (loc[:, 0] - loc[:, 1])[:, None] + intercept[:, 0] - intercept[:, 1]
    return Regression(at_zero + slope * (at_one - at_zero), at_one, slope, score, info)


def heldout(s, model):
    """Predict each context outcome from the other folds, never its own label."""
    mu = np.empty((s.n, 2))
    y = np.empty(s.n)
    draws = []
    split = KFold(FOLDS, shuffle=True, random_state=FOLD_SEED)
    for train, held in split.split(s.x):
        sub = proj.fold_inputs(s, train, held)
        estimates = proj.treatment_forecast(sub, model)
        mu[held] = estimates[: len(held)]
        draws.append(estimates[len(held) :])
        y[held] = proj.outcomes(s, train, held)
    return y, mu, np.mean(draws, axis=0)


def revise(s, choice, reference, y, held, new):
    """Compare the nuisance controls using the same fits for every update."""
    z, features = joint_features(s.x, s.query, choice)
    linear = regress(z, s.a, y, held, new)
    expanded = regress(features, s.a, y, held, new)
    factual = held[np.arange(s.n), s.a.astype(int)]
    weights = cells.weights(cells.encode(s.x), s.a, choice)["mixture"]
    pred = {
        "reference": reference,
        "folds": new,
        "balanced": new + weights @ (y - factual),
        "linear": linear.result,
        "shared": expanded.fixed,
        "calibrated": expanded.result,
        "increment": reference + (expanded.result - linear.result),
    }
    info = {
        "active": 1,
        "order": len(choice.winner),
        "slope": expanded.slope,
        "linear_slope": linear.slope,
        "width": features.shape[1],
        "out_of_fold_mse": float(np.mean((y - factual) ** 2)),
    }
    return pred, info


def predict(s, model, *, device="cpu"):
    """Public research entry. Only factual study records and a fixed predictor."""
    context = cells.encode(s.x)
    selected = cells.Assignment(context.cells, device=device).find(s.a)
    return with_selection(s, model, selected)


def with_selection(s, model, selected):
    """The study driver can reuse the same assignment design across endpoints."""
    ref = proj.treatment_forecast(s, model)
    if selected.winner:
        forecasts, info = revise(s, selected, ref, *heldout(s, model))
    else:
        forecasts = {name: ref for name in METHODS}
        info = {"active": 0, "order": 0}
    if s.outcome != "continuous":
        forecasts = {name: v.clip(0.0, 1.0) for name, v in forecasts.items()}
    return {name: v * s.unit for name, v in forecasts.items()}, info
