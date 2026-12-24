"""Optional assignment candidate on baseline measurements and products."""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit

from oci.swarm_pipeline.observed_variation import observed_variation
from oci.swarm_pipeline.sparse_prior import _fit_adaptive
from oci.swarm_pipeline.sparse_score import _score_dictionary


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

    raw = np.vstack((x_train, x_eval)).astype(float, copy=False)
    good = np.isfinite(raw)
    count = good[:n].sum(axis=0)
    mean = np.where(good[:n], raw[:n], 0.0).sum(axis=0) / np.maximum(count, 1)
    centered = np.where(good, raw - mean, 0.0)
    scale = np.sqrt((centered[:n] ** 2).mean(axis=0))
    keep = observed_variation(raw[:n]) & np.isfinite(scale) & (scale > 0.0)
    z = np.clip(centered[:, keep] / scale[keep], -6.0, 6.0)
    missing = (~good[:, (count > 0) & (count < n)]).astype(float)
    missing -= missing[:n].mean(axis=0)
    x = np.column_stack((z, missing))

    # An intercept takes the place of the constant effect in the existing
    # regression. Neither outcomes nor evaluation rows affect the screen.
    residual = a - a.mean()
    main, i, j, mass = _score_dictionary(x[:n], np.ones(n), residual)
    if not len(main):
        return np.full(len(x_eval), p)
    features = np.column_stack((x[:, main], x[:, i] * x[:, j]))
    design = features[:n].copy()
    design -= design.mean(axis=0)
    norms = np.linalg.norm(design, axis=0)
    valid = norms > 1e-8 * np.sqrt(n)
    beta = _fit_adaptive(design[:, valid] / norms[valid], residual, mass[valid])
    fitted = np.einsum("ij,j->i", features[:, valid], beta / norms[valid])
    # First-order logistic link around the training mean. The existing
    # simplex and Platt gate still run on held-out nuisance predictions.
    deviation = fitted[n:] - fitted[:n].mean()
    probability: np.ndarray = expit(logit(p) + deviation / (p * (1.0 - p)))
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
