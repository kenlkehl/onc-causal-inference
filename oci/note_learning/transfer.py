"""Optimize study features through a differentiable within-study predictor.

For pretraining only. Assignment in these auxiliary tasks is an independent
fair coin and responses are fully observed on a fixed endpoint scale.
"""

import torch
import torch.nn.functional as F


def penalties(raw):
    """Bound the condition number even for rank-deficient encounter data."""
    return 0.10 + F.softplus(raw)


def predict_held(x, y, query, raw):
    """Predict midpoint and half effect for each trial using only support Y."""
    if (
        x.ndim != 2
        or y.ndim != 2
        or query.ndim != 2
        or x.size(1) != query.size(1)
        or y.size(1) % 2
        or len(x) < 2
        or len(x) != len(y)
        or len(query) < 1
        or tuple(raw.shape) != (2,)
    ):
        raise ValueError("invalid study blocks")
    base = x.mean(0)
    a = x - base
    b = query - base
    # Unlike a full feature standardization this single scale does not
    # reverse learned differences in clinical evidence between tokens.
    energy = a.square().sum() / len(a)
    norm = energy.clamp_min(1.0e-6)
    gram = (a @ a.T) / norm
    test = (b @ a.T) / norm
    eye = torch.eye(len(x), device=x.device, dtype=x.dtype)
    adjusted = gram[None] + penalties(raw)[:, None, None] * eye
    response = (y - y.mean(dim=0)).view(len(y), 2, -1).transpose(0, 1)
    # Solve only two small systems with as many right-hand sides as held
    # patients. The support labels are used only after choosing weights.
    weights, code = torch.linalg.solve_ex(adjusted, test.T[None].expand(2, -1, -1))
    weights = torch.where(code[:, None, None].ne(0), torch.nan, weights)
    estimate = weights.transpose(1, 2) @ response
    return estimate.transpose(0, 1).reshape(len(query), -1)


def change(pred, target):
    """Improvement over a constant in squared error of patient differences."""
    if pred.shape != target.shape or len(pred) < 2 or pred.ndim != 2 or pred.size(1) % 2:
        raise ValueError("aligned response and prediction needed")
    p = pred - pred.mean(dim=0)
    y = target - target.mean(dim=0)
    delta = (2 * p * y - p.square()).sum(dim=0) / (len(pred) - 1)
    return delta.reshape(2, -1).mean(-1)


def score(x, y, raw, query):
    if not 2 <= query <= len(x) - 2 or len(x) != len(y):
        raise ValueError("need disjoint support and held observations")
    forecast = predict_held(x[:-query], y[:-query], x[-query:], raw)
    return change(forecast, y[-query:])


def leave_out(x, y, raw):
    """All leave-one-out predictions at a fixed, covariate-only ridge scale.

    With an unpenalized intercept, the residual operator for centered K is
    R = l (K + l I)^(-1) - 11'/n. The response of the patient being
    predicted has exactly zero weight, including in any centering.
    """
    if (
        x.ndim != 2
        or y.ndim != 2
        or len(x) != len(y)
        or len(x) < 3
        or y.size(1) == 0
        or y.size(1) % 2
        or tuple(raw.shape) != (2,)
    ):
        raise ValueError("invalid leave-out panel")
    n = len(x)
    a = x - x.mean(0)
    norm = (a.square().sum() / n).clamp_min(1.0e-6)
    gram = (a @ a.T) / norm
    eye = torch.eye(n, device=x.device, dtype=x.dtype)
    lam = penalties(raw)[:, None, None]
    inverse, code = torch.linalg.inv_ex(gram[None] + lam * eye)
    inverse = torch.where(code[:, None, None].ne(0), torch.nan, inverse)
    residual = lam * inverse - 1.0 / n
    diagonal = torch.diagonal(residual, dim1=1, dim2=2)
    weight = -residual.masked_fill(eye.bool()[None], 0.0) / diagonal[:, :, None]
    response = y.reshape(n, 2, -1).transpose(0, 1)
    return (weight @ response).transpose(0, 1).reshape(n, -1)


def leave_score(x, y, raw):
    """MSE gain over the other-patients mean for the same held record.

    Do not center across predictions. Each of the other predictions can
    contain the outcome of this patient.
    """
    p = leave_out(x, y, raw)
    base = (y.sum(0) - y) / (len(y) - 1)
    gain = (p - base) * (2 * y - p - base)
    return gain.reshape(len(y), 2, -1).mean((0, 2))
