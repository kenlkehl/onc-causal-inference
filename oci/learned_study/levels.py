"""Combine different study learners separately for levels and patient deviations.

All origin choices are functions of the observed context. A new patient's
prediction is unchanged by the presence of any other query patient.
"""

import numpy as np

from oci.estimator_lab import network


def ensemble(bank, model):
    """Four channels, in natural outcome units, before clipping either arm."""
    if not all(bank.support):
        raise ValueError("follow-up insufficient")
    w = network.channel_weights(bank.features, model)
    return np.einsum("nik,ik->ni", bank.design(), w).reshape(-1, 2, 2)


def neural(evidence, model):
    """Center the two linear arm functions at their context intercepts."""
    import torch

    with torch.no_grad():
        intercept, weights = model({k: t[None] for k, t in evidence.context.items()})
        slopes = evidence.query @ weights[0].T
        center = (intercept[0] * evidence.scale + evidence.location) * evidence.unit
        parts = torch.stack(
            [center.expand_as(slopes), slopes * (evidence.scale * evidence.unit)], 2
        )
        pred = torch.stack([parts.mean(1), parts[:, 1] - parts[:, 0]], 1)
    return pred.cpu().double().numpy()


def means(matrix, w, *, upper=None):
    """matrix axes are query, midpoint or effect, level or deviation, model."""
    if (
        matrix.ndim != 4
        or matrix.shape[1:3] != (2, 2)
        or matrix.shape[1:] != w.shape
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("unexpected channel dimensions or values")
    if (
        not np.isfinite(w).all()
        or w.min() < -1.0e-7
        or w.sum(-1).max() > 1.0 + 1.0e-7
        or abs(w[0, 0].sum() - 1) > 1.0e-7
    ):
        raise ValueError("invalid mixing weights")
    m, d = np.einsum("nijk,ijk->ni", matrix, w).T
    arms = m[:, None] + d[:, None] * np.array([-0.5, 0.5])
    if upper is None:
        return arms
    if not np.isfinite(upper) or upper <= 0:
        raise ValueError("invalid prediction range")
    return arms.clip(0.0, upper)


def one(count, model):
    w = np.zeros((2, 2, count))
    w[:, :, model] = 1.0
    return w


def moments(matrix, assigned, y, *, scale, center, upper=None):
    """Unbiased risk up to a constant for independent fair assignments.

    Moments for each study, target, and patient versus population risk.
    Each queried response is used only for the linear part of the loss.
    """
    n = len(y)
    a = np.asarray(assigned)
    if (
        n != len(matrix)
        or a.shape != (n,)
        or not np.isin(a, [0, 1]).all()
        or not np.isfinite(y).all()
        or np.shape(y) != (n,)
        or not scale > 0
    ):
        raise ValueError("expect a fair randomized response per patient")
    base = means(matrix, one(matrix.shape[-1], 0), upper=upper)
    residual = y - base[np.arange(n), a.astype(int)]
    labels = (
        np.column_stack(
            (base.mean(1) + residual - center, base[:, 1] - base[:, 0] + 2 * (2 * a - 1) * residual)
        )
        / scale
    )
    design = matrix.copy()
    design[:, 0, 0] -= center
    design = design.reshape(n, 2, -1).transpose(1, 0, 2) / scale
    g = design.mean(1)
    gram = design.transpose(0, 2, 1) @ design / n
    cross = (design * labels.T[:, :, None]).mean(1)
    return np.stack((gram, g[:, :, None] * g[:, None, :]), 1), np.stack(
        (cross, g * labels.mean(0)[:, None]), 1
    )
