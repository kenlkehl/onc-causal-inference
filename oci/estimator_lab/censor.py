"""Cross-fitted conditional restricted-time signals from observed follow-up.

See the estimator lab methods note for the continuous-time identity and
conditions. Working rates are piecewise constant with varying coefficients.
A modeling assumption of exchangeable censoring within measured covariates
and treatment is still required.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedKFold

from .candidates import make_library
from .pseudo import working_response


@dataclass(frozen=True)
class FollowUp:
    signal: np.ndarray
    prediction: np.ndarray
    support: tuple
    low_followup: float
    max_weight: float


def exp_average(v):
    # Integral of exp(v*u) from 0 to 1.
    return np.divide(np.expm1(v), v, out=np.ones_like(v), where=v != 0)


def adjusted(time, event, hazard, censor, *, minimum=0.05):
    """Return an augmented RMST response on a unit horizon.

    Integrate the compensated event process exactly for the fitted,
    piecewise exponential working distributions. The inverse censor
    weights are regularized where conditional support is weak.
    """
    n = len(time)
    if (
        hazard.ndim != 2
        or not hazard.shape[1]
        or hazard.shape != censor.shape
        or len(hazard) != n
        or event.shape != (n,)
        or time.shape != (n,)
        or (hazard < 0).any()
        or (censor < 0).any()
        or not np.isfinite(hazard).all()
        or not np.isfinite(censor).all()
        or not np.isin(event, [0, 1]).all()
        or not np.isfinite(time).all()
        or time.min() < 0
        or time.max() > 1
        or not 0.0 < minimum <= 1.0
    ):
        raise ValueError("expect unit follow-up and nonnegative finite rates")
    b = hazard.shape[1]
    width = 1.0 / b
    r = np.zeros((n, b + 1))
    for k in range(b - 1, -1, -1):
        z = -width * hazard[:, k]
        r[:, k] = width * exp_average(z) + np.exp(z) * r[:, k + 1]
    cum = np.minimum(-np.log(minimum), np.cumsum(censor * width, axis=1))
    prev = np.column_stack([np.zeros(n), cum[:, :-1]])
    g = (cum - prev) * b
    v = np.clip(time[:, None] - np.arange(b) * width, 0.0, width)
    # For u in [0,v] in a bin, h*r(u)=1+(h*r(right)-1)*exp(-h*(width-u)).
    remaining = width - v
    end = np.exp(-hazard * remaining)
    integral = (
        v
        * np.exp(prev)
        * (
            exp_average(g * v)
            + (hazard * r[:, 1:] - 1.0) * end * np.exp(g * v) * exp_average(-(hazard + g) * v)
        )
    )
    last = np.minimum(b - 1, (time * b).astype(int))
    ids = np.arange(n), last
    residual = (
        remaining[ids] * exp_average(-hazard[ids] * remaining[ids]) + end[ids] * r[:, 1:][ids]
    )
    weight = np.exp(prev[ids] + g[ids] * v[ids])
    signal = r[:, 0] + integral.sum(1) - event * weight * residual
    return signal, r[:, 0], weight


def _hazards(z, xq, t, status, b=6, *, prior=8.0):
    """Arm-specific penalized piecewise Poisson regression.

    Time-varying slopes are penalized more than shared slopes. Select
    using only events and at-risk exposure in a nuisance training fold.
    """
    n = len(t)
    if not len(t) or len(z) != n:
        raise ValueError("empty arm")
    if not status.any():
        return np.zeros((len(xq), b))
    grid = np.arange(b) / b
    exposure = np.clip(t[:, None] - grid, 0.0, 1.0 / b)
    events = np.eye(b)[np.minimum(b - 1, (t * b).astype(int))] * status[:, None]
    deaths = events.sum(0)
    total = exposure.sum(0)
    base = np.clip(status.sum() / max(t.sum(), 1.0), 0.01, 20.0)
    rates = (deaths + 0.5) / (total + 0.5 / base)
    dt = 2.0 * (grid + 0.5 / b) - 1.0
    residual = events - exposure * rates
    err = residual.sum(1)
    moving = residual @ dt
    score = abs(z.T @ err) / max(np.linalg.norm(err), 0.01)
    trend = abs(z.T @ moving) / max(np.linalg.norm(moving), 0.01)
    evidence = np.maximum(score, trend * 0.85)
    # Control degrees of freedom for rare censoring and small training folds.
    count = min(16, int(np.sqrt(status.sum())))
    top = np.argsort(-evidence, kind="stable")[:count]
    top = top[evidence[top] > min(3.6, np.sqrt(np.log(1.0 + len(evidence))) + 0.8)]
    x = z[:, top]
    v = xq[:, top]
    d = len(top)
    if not d:
        return np.broadcast_to(rates, (len(xq), b)).copy()
    scale = np.maximum(x.std(0), 0.2)
    center = x.mean(0)
    x = ((x - center) / scale).clip(-4.0, 4.0)
    v = ((v - center) / scale).clip(-4.0, 4.0)
    alpha = np.log(rates)
    beta = np.zeros((2, d))
    # Penalize extreme fitted rates where there was little follow-up.
    for _ in range(7):
        slopes = beta[0] + dt[:, None] * beta[1]
        eta = alpha + x @ slopes.T
        w = exposure * np.exp(eta.clip(-12.0, 5.0))
        diff = events - w
        # Pseudo exposure of half an event per interval for baseline stability.
        extra = 0.5 * np.exp(alpha) / base
        h0 = w.sum(0) + extra
        r0 = diff.sum(0) + 0.5 - extra
        a = x.T @ diff
        rhs = np.r_[a.sum(1), a @ dt]
        g = x.T @ w
        ab = np.vstack([g, g * dt])
        h = np.empty((d * 2, d * 2))
        h[:d, :d] = x.T @ (x * w.sum(1, keepdims=True))
        h[:d, d:] = x.T @ (x * (w @ dt)[:, None])
        h[d:, :d] = h[:d, d:]
        h[d:, d:] = x.T @ (x * (w @ (dt * dt))[:, None])
        pen = np.r_[np.full(d, prior), np.full(d, prior * 3.0)]
        h.flat[:: 2 * d + 1] += pen
        rhs -= pen * beta.ravel()
        move = np.linalg.solve(h - (ab / h0) @ ab.T, rhs - ab @ (r0 / h0))
        shift = (r0 - ab.T @ move) / h0
        diff = move.reshape(2, d)
        upper = np.abs(shift + x @ (diff[0] + dt[:, None] * diff[1]).T).max()
        step = min(1.0, 1.25 / max(1.0e-6, upper))
        alpha += shift * step
        beta += diff * step
        if upper < 0.001:
            break
    return np.exp((alpha + v @ (beta[0] + dt[:, None] * beta[1]).T).clip(-10.0, 4.0))


def conditional(study, *, folds=3, bins=6, minimum=0.05):
    if study.outcome != "rmst":
        raise ValueError("expected restricted time")
    time = study.y / study.unit
    event = study.event
    loss = (time < 1.0) & (event == 0)
    n = study.n
    _y, support = working_response(study)
    if not loss.any():
        return FollowUp(time.copy(), time.copy(), tuple(support), 0.0, 1.0)
    if folds < 2 or min(study.a.sum(), (1.0 - study.a).sum()) < folds or bins < 1:
        raise ValueError("insufficient follow-up folds")
    hazards = np.empty((n, bins))
    censor = np.empty_like(hazards)
    for train, held in StratifiedKFold(folds, shuffle=True, random_state=207734).split(
        study.x, study.a
    ):
        if min(study.a[train].sum(), (1.0 - study.a[train]).sum()) < 3:
            raise ValueError("at least three observations per arm in each training fold required")
        sub = study.split(train, held)
        risk, _ = working_response(sub)
        follow = loss[train] - time[train] * loss[train].sum() / max(0.01, time[train].sum())
        event_terms = make_library(sub, risk, order=2, limit=16).terms
        censor_terms = make_library(sub, follow, order=2, limit=16).terms
        for a in range(2):
            tr = np.flatnonzero(sub.a == a)
            va = np.flatnonzero(study.a[held] == a)
            for arr, terms, indicator in [
                (hazards, event_terms, event),
                (censor, censor_terms, loss),
            ]:
                arr[held[va]] = _hazards(
                    terms[tr], terms[len(train) + va], time[train[tr]], indicator[train[tr]], bins
                )
    out, pred, weights = adjusted(time, event, hazards, censor, minimum=minimum)
    at_risk = np.exp(-censor.mean(1))
    return FollowUp(
        out, pred, tuple(support), float((at_risk < minimum).mean()), float(weights.max())
    )
