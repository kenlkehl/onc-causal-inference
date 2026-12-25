"""Optional assignment candidate on baseline measurements and products."""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit

from oci.swarm_pipeline.observed_variation import scale_observed
from oci.swarm_pipeline.sparse_prior import _fit_adaptive
from oci.swarm_pipeline.sparse_score import _score_dictionary, _strongest


def _fit_logistic(x: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Regularized Bernoulli likelihood on a small standardized dictionary.

    Unit ridge on slopes, unpenalized intercept. Backtracking keeps Newton
    steps stable for a rare arm or perfect separation.
    """
    design = np.column_stack((np.ones(len(a)), x))
    penalty = np.r_[0.0, np.ones(x.shape[1])]
    coef = np.zeros(design.shape[1])
    coef[0] = logit(a.mean())

    def loss(b):
        eta = design @ b
        return float(
            np.sum(np.logaddexp(0.0, (1.0 - 2.0 * a) * eta)) + 0.5 * (penalty * b) @ b
        )

    for _ in range(64):
        prob = expit(design @ coef)
        grad = design.T @ (prob - a) + penalty * coef
        hess = (design.T * (prob * (1.0 - prob))) @ design + np.diag(penalty)
        step = np.linalg.solve(hess, grad)
        if np.max(np.abs(step)) < 1e-11:
            break
        initial = loss(coef)
        slope = float(grad @ step)
        frac = 1.0
        while loss(coef - frac * step) > initial - 1e-4 * frac * slope + 1e-12 * (
            1.0 + initial
        ):
            frac *= 0.5
            if frac < 1e-12:
                raise ArithmeticError("No descent step in sparse assignment likelihood")
        coef -= frac * step
    else:
        raise ArithmeticError("Sparse assignment likelihood did not converge")
    return coef


def sparse_propensity(
    x_train: np.ndarray, x_eval: np.ndarray, treatment: np.ndarray
) -> np.ndarray:
    """Fit a sparse working regression of assignment using training rows only."""
    n = len(x_train)
    a = np.asarray(treatment, dtype=float)
    if not n or a.shape != (n,) or not np.isin(a, (0, 1)).all():
        raise ValueError("Expected one binary assignment per training row")
    p = float(np.clip(a.mean(), 1e-4, 1.0 - 1e-4))
    if n < 24 or not x_train.shape[1] or np.ptp(a) == 0:
        return np.full(len(x_eval), p)

    tr, ev = scale_observed(x_train, x_eval)
    assert tr is not None and ev is not None
    x = np.vstack((tr, ev))

    # An intercept takes the place of the constant effect in the existing
    # regression. Neither outcomes nor evaluation rows affect the screen.
    residual = a - a.mean()
    main, i, j, mass = _score_dictionary(x[:n], np.ones(n), residual)
    if not len(main):
        return np.full(len(x_eval), p)
    features = np.column_stack((x[:, main], x[:, i] * x[:, j]))
    center = features[:n].mean(axis=0)
    design = features[:n] - center
    norms = np.linalg.norm(design, axis=0)
    valid = norms > 1e-8 * np.sqrt(n)
    # Adaptive linear coefficients screen directions only. Require at least
    # one marginal Bernoulli noise SD on unit-norm columns. Limit the joint
    # refit and never use column order to resolve a boundary tie.
    beta = _fit_adaptive(design[:, valid] / norms[valid], residual, mass[valid])
    magnitude = np.abs(beta) / np.sqrt(p * (1.0 - p))
    chosen = _strongest(magnitude, min(32, n // 12))
    cols = np.flatnonzero(valid)[chosen[magnitude[chosen] >= 1.0]]
    if not len(cols):
        return np.full(len(x_eval), p)
    z = (features[:, cols] - center[cols]) * (np.sqrt(n) / norms[cols])
    coef = _fit_logistic(z[:n], a)
    logits = coef[0] + np.einsum(
        "ij,j->i", np.ascontiguousarray(z[n:]), coef[1:], optimize=False
    )
    probability: np.ndarray = expit(logits)
    clipped: np.ndarray = np.clip(probability, 1e-6, 1.0 - 1e-6)
    return clipped


def sparse_propensity_fold(
    data: tuple[np.ndarray, np.ndarray, np.ndarray],
    treatment: np.ndarray,
    rows: np.ndarray,
    hold: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Match the existing propensity candidate interfaces at every split."""
    train, valid, query = data
    evaluation = np.vstack((valid, query)) if hold is None else train[hold]
    pred = sparse_propensity(train[rows], evaluation, treatment[rows])
    if hold is not None:
        return pred, None
    return pred[: len(valid)], pred[len(valid) :]
