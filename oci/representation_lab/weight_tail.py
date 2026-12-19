"""Estimate the average cost of limiting follow-up weights separately from CATE.

The estimated direction uses pretreatment features and observed follow-up.
A common local multiplicative event-hazard error within an arm is a working
approximation for the correction. It is not the model for patient outcomes.
"""

from dataclasses import dataclass

import numpy as np

from oci.estimator_lab import censor, pseudo

from . import followup

LIGHT = 5.0
HEAVY = 20.0
METHODS = ("full", "limited", "mean", "scaled", "shrunk")


def sensitivity(event_rate, censoring, *, light=LIGHT, heavy=HEAVY):
    """Return the derivative of the conditional mean difference of the signals.

    The derivative is taken at a correct event model with true hazard
    (1 - epsilon) times the working event hazard. The two regularized
    cumulative censoring hazards interpolate their capped bin endpoints,
    exactly as in censor.adjusted. Time is in units of the study horizon.
    """
    event = np.asarray(event_rate, float)
    loss = np.asarray(censoring, float)
    if (
        not 1 <= light <= heavy
        or not np.isfinite(heavy)
        or event.ndim != 2
        or event.shape != loss.shape
        or not event.shape[1]
        or not np.isfinite(event).all()
        or not np.isfinite(loss).all()
        or (event < 0).any()
        or (loss < 0).any()
    ):
        raise ValueError("invalid working rates or weight limits")
    n, m = event.shape
    answer = np.zeros(n)
    idx = loss.mean(1) > np.log(light)
    if not idx.any() or light == heavy:
        return answer
    event = event[idx]
    loss = loss[idx]
    width = 1 / m
    g = np.cumsum(loss * width, 1)
    c = np.column_stack([np.zeros(len(g)), g])
    low = np.minimum(c, np.log(light))
    high = np.minimum(c, np.log(heavy))
    survival = np.cumsum(event * width, 1)
    h0 = np.column_stack([np.zeros(len(g)), survival[:, :-1]])
    # Remaining expected time conditional on being alive at the bin endpoint.
    next_time = np.zeros_like(g)
    for j in reversed(range(1, m)):
        v = -event[:, j] * width
        next_time[:, j - 1] = (
            width * censor.exp_average(v) + np.exp(v) * next_time[:, j]
        )
    nodes, weights = np.polynomial.legendre.leggauss(10)
    out = np.zeros(len(g))
    for t, wt in zip(0.5 + 0.5 * nodes, 0.5 * weights, strict=True):

        def at(v, t=t):
            return v[:, :-1] * (1 - t) + v[:, 1:] * t

        gap = np.exp(at(high) - at(c)) - np.exp(at(low) - at(c))
        p = np.exp(-h0 - event * (width * t))
        rem = width * (1 - t)
        r = rem * censor.exp_average(-event * rem) + np.exp(-event * rem) * next_time
        out += (width * wt) * (event * p * gap * r).sum(1)
    answer[idx] = out
    return answer


@dataclass(frozen=True)
class Signals:
    full: np.ndarray
    limited: np.ndarray
    direction: np.ndarray
    query: np.ndarray


def signals(study, *, folds=3, bins=6, inner=2):
    if study.outcome != "rmst":
        raise ValueError("expected restricted survival study")
    time, lost = followup._follow(study)
    _, support = pseudo.working_response(study)
    if not all(support):
        raise ValueError("insufficient observed follow-up")
    if not lost.any():
        return Signals(
            time.copy(), time.copy(), np.zeros(study.n), np.zeros((len(study.query), 2))
        )
    hazard = followup.estimate(study, folds=folds, bins=bins, inner=inner)
    args = (time, study.event, hazard.event, hazard.calibrated)
    full = censor.adjusted(*args, minimum=1 / HEAVY)[0]
    limited = censor.adjusted(*args, minimum=1 / LIGHT)[0]
    direction = sensitivity(hazard.event, hazard.calibrated)
    query = np.zeros((len(study.query), 2))
    if np.any(direction > 0):
        scales = hazard.shrink.mean(0)
        for a, (g0, g1, h) in enumerate(followup.forecast(study, bins)):
            g = followup.blend(g0, g1, scales[a])
            query[:, a] = sensitivity(h, g)
    return Signals(full, limited, direction, query)


def adjustment(s, treatment):
    if (
        treatment.shape != s.full.shape
        or s.full.ndim != 1
        or s.limited.shape != treatment.shape
        or s.direction.shape != treatment.shape
        or s.query.ndim != 2
        or s.query.shape[1] != 2
        or not np.array_equal(np.unique(treatment), [0, 1])
        or min(s.query.min(), s.direction.min()) < 0
        or not all(
            np.isfinite(v).all() for v in [s.full, s.limited, s.direction, s.query]
        )
    ):
        raise ValueError("invalid response signals")
    # delta has the same unit (a fraction of the horizon) as the fitted responses.
    delta = s.full - s.limited
    result = {k: np.zeros_like(s.query, dtype=float) for k in METHODS[2:]}
    diag = {}
    for a in (0, 1):
        mask = treatment == a
        d = delta[mask]
        num = float(d.sum())
        denominator = float(s.direction[mask].sum())
        second = float(d @ d)
        result["mean"][:, a] = d.mean()
        coef = num / denominator if denominator > 1.0e-12 else 0.0
        weight = (
            denominator**2 / (denominator**2 + second) if denominator > 1.0e-12 else 0.0
        )
        # Restrict extrapolation to the scale of the local approximation.
        result["scaled"][:, a] = np.clip(coef, -1, 1) * s.query[:, a]
        result["shrunk"][:, a] = np.clip(coef * weight, -1, 1) * s.query[:, a]
        diag["arm" + str(a)] = {
            "mean": float(d.mean()),
            "scale": coef,
            "weight": weight,
            "tail": float(np.mean(s.direction[mask] > 0)),
        }
    return result, diag


def fits(study, regress):
    s = signals(study)
    corrections, stats = adjustment(s, study.a)
    full = regress(study, s.full)
    limited = (
        regress(study, s.limited) if not np.array_equal(s.full, s.limited) else full
    )
    answer = {"full": full, "limited": limited}
    for k, d in corrections.items():
        answer[k] = {
            name: np.clip(value + study.unit * d, 0, study.unit)
            for name, value in limited.items()
        }
    return answer, stats
