"""Adaptive follow-up models for restricted-mean regression.

Within each training fold, learn how much covariate dependence the censoring
model predicts on new people. The outer held-out patients never take part in
this choice. Event process and time discretization match the reference fit.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedKFold

from oci.estimator_lab import censor
from oci.estimator_lab.candidates import make_library
from oci.estimator_lab.pseudo import working_response

MODES = ("original", "limited", "marginal", "calibrated")


@dataclass(frozen=True)
class Fits:
    event: np.ndarray
    marginal: np.ndarray
    conditional: np.ndarray
    calibrated: np.ndarray
    shrink: np.ndarray


def blend(h0, h1, scale):
    """Interpolate log-rates. Allow an arm without observed censoring."""
    if h0.shape != h1.shape or not 0 <= scale <= 1:
        raise ValueError("mismatched rates or invalid scale")
    if scale == 0:
        return h0.copy()
    if scale == 1:
        return h1.copy()
    return h0 ** (1 - scale) * h1**scale


def shrinkage(t, status, flat, rich, *, precision=4.0):
    """Choose a single coefficient using the observed censoring process.

    The score is the derivative of the penalized, piecewise-constant Poisson
    log likelihood along a fixed log-rate segment. Both endpoints are
    predictions held out within the outer training set.
    """
    n = len(t)
    if (
        flat.shape != rich.shape
        or flat.ndim != 2
        or len(flat) != n
        or not flat.shape[1]
        or status.shape != (n,)
        or t.shape != (n,)
        or not np.isin(status, [0, 1]).all()
        or not np.all((t >= 0) & (t <= 1))
        or not np.isfinite(flat).all()
        or not np.isfinite(rich).all()
        or (flat < 0).any()
        or (rich < 0).any()
        or np.any((flat == 0) != (rich == 0))
        or not 0 <= precision < np.inf
    ):
        raise ValueError("invalid follow-up rate panel")
    bins = flat.shape[1]
    exposure = np.clip(t[:, None] - np.arange(bins) / bins, 0.0, 1.0 / bins)
    hit = np.minimum(bins - 1, (t * bins).astype(int))
    x = np.log(np.divide(rich, flat, out=np.ones_like(flat), where=flat > 0))
    target = (x[np.arange(n), hit] * status).sum()
    base = exposure * flat * x

    def score(z):
        return target - (base * np.exp(z * x)).sum() - precision * z

    if score(0.0) <= 0:
        return 0.0
    if score(1.0) >= 0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(32):
        mid = (lo + hi) * 0.5
        if score(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) * 0.5


def _follow(study):
    t = study.y / study.unit
    return t, (t < 1.0) & (study.event == 0)


def forecast(sub, bins, *, include_event=True):
    """Fit on the context of sub, return rates only for the query patients."""
    t, status = _follow(sub)
    train = status - t * status.sum() / max(0.01, t.sum())
    z = make_library(sub, train, order=2, limit=16).terms
    event = None
    if include_event:
        y, _ = working_response(sub)
        event = make_library(sub, y, order=2, limit=16).terms
    both = []
    for a in (0, 1):
        idx = np.flatnonzero(sub.a == a)

        def fit(terms, target, idx=idx):
            return censor._hazards(
                terms[idx], terms[sub.n :], t[idx], target[idx], bins
            )

        both.append(
            (
                fit(z[:, :0], status),
                fit(z, status),
                None if event is None else fit(event, sub.event),
            )
        )
    return both


def choose(sub, bins, inner):
    """Calibrate on cross-fitted predictions for the outer training sample."""
    flat = np.empty((sub.n, bins))
    rich = np.empty_like(flat)
    for tr, va in StratifiedKFold(inner, shuffle=True, random_state=818075).split(
        sub.x, sub.a
    ):
        pred = forecast(sub.split(tr, va), bins, include_event=False)
        for a, (base, full, _) in enumerate(pred):
            keep = sub.a[va] == a
            flat[va[keep]] = base[keep]
            rich[va[keep]] = full[keep]
    t, status = _follow(sub)
    out = []
    for a in (0, 1):
        m = sub.a == a
        out.append(shrinkage(t[m], status[m], flat[m], rich[m]))
    return np.array(out)


def estimate(study, *, folds=3, bins=6, inner=2):
    """Supply three matched nuisance estimates without touching query outcomes."""
    if study.outcome != "rmst" or min(folds, inner) < 2 or bins < 1:
        raise ValueError("expected survival outcome and valid cross-fitting")
    width = min(np.bincount(study.a.astype(int)))
    after = width - int(np.ceil(width / folds))
    if width < folds or after < inner or after - int(np.ceil(after / inner)) < 3:
        raise ValueError("not enough people per arm for nested calibration")
    shape = (study.n, bins)
    event, flat, rich, adaptive = (np.full(shape, np.nan) for _ in range(4))
    coef = []
    for tr, va in StratifiedKFold(folds, shuffle=True, random_state=207734).split(
        study.x, study.a
    ):
        sub = study.split(tr, va)
        scales = choose(sub, bins, inner)
        coef.append(scales)
        for a, (m, h, e) in enumerate(forecast(sub, bins)):
            mask = study.a[va] == a
            ids = va[mask]
            event[ids] = e[mask]
            flat[ids] = m[mask]
            rich[ids] = h[mask]
            adaptive[ids] = blend(m[mask], h[mask], scales[a])
    return Fits(event, flat, rich, adaptive, np.array(coef))


def signals(study, *, folds=3, bins=6, inner=2):
    """Return a common event model with four rules for the follow-up weights."""
    if study.outcome != "rmst":
        raise ValueError("expected survival endpoint")
    time, loss = _follow(study)
    _, support = working_response(study)
    if not all(support):
        raise ValueError("insufficient observed follow-up")
    if not loss.any():
        f = censor.FollowUp(time.copy(), time.copy(), tuple(support), 0.0, 1.0)
        return {k: f for k in MODES}, np.zeros((folds, 2))
    hazard = estimate(study, folds=folds, bins=bins, inner=inner)
    out = {}
    for label, rate, minimum in [
        ("original", hazard.conditional, 0.05),
        ("limited", hazard.conditional, 0.20),
        ("marginal", hazard.marginal, 0.05),
        ("calibrated", hazard.calibrated, 0.05),
    ]:
        y, p, w = censor.adjusted(
            time, study.event, hazard.event, rate, minimum=minimum
        )
        bad = np.exp(-rate.mean(1)) < minimum
        out[label] = censor.FollowUp(
            y, p, tuple(support), float(bad.mean()), float(w.max())
        )
    return out, hazard.shrink
