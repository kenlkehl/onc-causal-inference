"""Fit combinations from aggregate moments of independent randomized responses.

Outcomes from the people who receive predictions are reserved for fitting the
combination. They are never available to the candidate study estimators.
"""

import numpy as np
from scipy.optimize import minimize

from . import levels

RIDGE = 1.0e-4


def statistics(matrix, study, assigned, response):
    """Use the context scale. No query outcomes go into scaling the loss."""
    if study.outcome == "continuous":
        scale = float(np.std(study.y))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("constant continuous outcome in context")
        center, upper = float(study.y.mean()), None
    else:
        center, scale, upper = 0.0, 0.4 * study.unit, study.unit
    return levels.moments(
        np.asarray(matrix, dtype=float),
        np.asarray(assigned, dtype=float),
        np.asarray(response, dtype=float),
        scale=scale,
        center=center,
        upper=upper,
    )


def candidate(w, midpoint):
    """Linear minimization on two simplices, each with an optional zero."""
    g = w.reshape(2, -1)
    s = np.zeros_like(g)
    for i, row in enumerate(g):
        k = row.argmin()
        if (i == 0 and midpoint) or row[k] < 0:
            s[i, k] = 1.0
    return s.ravel()


def solve(gram, target, *, midpoint, penalty=RIDGE):
    """Convex quadratic for a level and a deviation. Certify near optimality.

    The midpoint level must preserve a translation of all continuous responses.
    Other channels may abstain by allocating weight to zero. Ties are resolved
    towards the original reference learner with a small, fixed quadratic penalty.
    """
    p = len(target)
    if (
        p < 2
        or p % 2
        or gram.shape != (p, p)
        or target.shape != (p,)
        or not np.isfinite(gram).all()
        or not np.isfinite(target).all()
        or not np.allclose(gram, gram.T)
        or np.linalg.eigvalsh(gram)[0] < -1e-8
        or penalty < 0
        or not np.isfinite(penalty)
    ):
        raise ValueError("invalid quadratic program")
    start = np.zeros(p)
    start[[0, p // 2]] = 1.0
    q = gram + np.eye(p) * penalty
    r = target + penalty * start
    eye = np.repeat(np.eye(2), p // 2, 1)
    constraints = [
        {
            "type": "eq" if i == 0 and midpoint else "ineq",
            "fun": lambda w, j=i: 1.0 - eye[j] @ w,
            "jac": lambda w, j=i: -eye[j],
        }
        for i in range(2)
    ]
    scale = max(1.0e-7, np.abs(q).max(), np.abs(r).max())
    result = minimize(
        lambda x: float(x @ (q @ x - 2 * r)) / scale,
        start,
        jac=lambda x: 2 * (q @ x - r) / scale,
        constraints=constraints,
        bounds=[(0.0, 1.0)] * p,
        method="SLSQP",
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    x = result.x.clip(0, 1).reshape(2, -1)
    for i, row in enumerate(x):
        if (midpoint and i == 0) or row.sum() > 1.0:
            row /= row.sum()
    g = 2 * (q @ x.ravel() - r)
    # Convexity bounds suboptimality at x by g dot (x - argmin_z g dot z).
    if not np.isfinite(x).all() or g @ (x.ravel() - candidate(g, midpoint)) > 2e-6 * scale:
        raise ArithmeticError(f"failed to certify mixture: {result.message}")
    return x


def fit(grams, targets, *, cohort=(1.0, 2.0), penalty=RIDGE):
    """Equally weight studies. Fit the treatment contrast separately from the midpoint."""
    if (
        grams.ndim != 5
        or grams.shape[:4] != (*targets.shape[:3], targets.shape[-1])
        or targets.ndim != 4
        or targets.shape[1:3] != (2, 2)
        or grams.shape[-1] != targets.shape[-1]
        or len(grams) < 1
        or np.shape(cohort) != (2,)
        or np.min(cohort) < 0
    ):
        raise ValueError("invalid observed study moments")
    g, h = grams.mean(0), targets.mean(0)
    return np.stack(
        [
            solve(
                g[t, 0] + cohort[t] * g[t, 1],
                h[t, 0] + cohort[t] * h[t, 1],
                midpoint=t == 0,
                penalty=penalty,
            )
            for t in range(2)
        ]
    )


def loss(grams, targets, w, *, reference=None):
    """Patient and cohort squared losses per study up to choice-independent constants."""
    z = w.reshape(2, -1)
    ans = np.einsum("ntkij,ti,tj->ntk", grams, z, z) - 2 * np.einsum("ntki,ti->ntk", targets, z)
    if reference is not None:
        ans -= loss(grams, targets, reference)
    return ans


def swap(count):
    """A fixed check uses reference patient variation with the second model's study levels."""
    if count < 2:
        raise ValueError("need at least two models")
    w = levels.one(count, 0)
    w[:, 0, :] = levels.one(count, 1)[:, 0, :]
    return w
