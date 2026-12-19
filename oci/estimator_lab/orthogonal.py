"""An R-learner competitor. Learn nuisance regressions in separate folds."""

import numpy as np
from sklearn.model_selection import StratifiedKFold

from .candidates import make_library
from .pseudo import working_response


def regress(x, y, prior, components=6, sweeps=2, group=None):
    """Univariate-response sparse regression with an unpenalized intercept.

    A small dense block can enter jointly, with one empirical ridge penalty.
    """
    n = len(y)
    design = np.asfortranarray(x[:n])
    info = np.sum(design * design, axis=0)
    m = y.mean()
    signal = y - m
    energy = signal @ signal
    if energy < 1.0e-12 or not len(info):
        return np.full(len(x) - n, m)
    beta = np.zeros((components, len(info)))
    partial = np.zeros((n, components), order="F")
    scale2 = energy / n * np.array([0.05, 0.18, 0.45])[:, None] ** 2
    res = signal.copy()
    penalty = np.log(prior / len(scale2))
    zbeta = None
    zpred = np.zeros(n)
    for _ in range(sweeps):
        var = max(energy / n * 0.05, np.mean(res**2))
        wgt = scale2 / (var + info * scale2)
        offset = penalty - 0.5 * np.log1p(info * scale2 / var)
        for h in range(components):
            res += partial[:, h]
            score = design.T @ res
            slope = score * wgt
            logw = offset + 0.5 * score * slope / var
            top = max(0.0, logw.max())
            mass = np.exp(logw - top)
            beta[h] = (slope * mass).sum(0) / (mass.sum() + (2 - prior.sum()) * np.exp(-top))
            partial[:, h] = design @ beta[h]
            res -= partial[:, h]
        if group is not None and group.shape[1]:
            z = group[:n]
            res += zpred
            # Whitened on this fold only. Ridge shrinkage uses observed block energy.
            unreg = z.T @ res / n
            zbeta = unreg * max(0.0, 1.0 - var * len(unreg) / max(1.0e-14, n * (unreg @ unreg)))
            zpred = z @ zbeta
            res -= zpred
    prediction = m + x[n:] @ beta.sum(0)
    if zbeta is not None:
        prediction += group[n:] @ zbeta
    return prediction


def residualize(study, folds=3):
    n = study.n
    out = np.empty((n, 2))
    observed = np.empty(n)
    avg = []
    for tr, va in StratifiedKFold(folds, shuffle=True, random_state=5012).split(study.x, study.a):
        both = np.vstack([study.x[va], study.query])
        part = type(study)(
            study.x[tr],
            study.a[tr],
            study.y[tr],
            both,
            study.outcome,
            None if study.event is None else study.event[tr],
            study.horizon,
            study.embedded,
        )
        y, _ = working_response(part)
        lib = make_library(part, y, order=2, limit=24)
        scores = np.column_stack(
            [regress(lib.terms, target, lib.prior, group=lib.block) for target in (part.a, y)]
        )
        scores[:, 0] = np.clip(scores[:, 0], 0.04, 0.96)
        out[va] = scores[: len(va)]
        avg.append(scores[len(va) :])
        observed[va] = study.y[va] / study.unit
    if study.event is not None:
        # The response transformation uses a pooled within-arm KM influence.
        # It is not part of either nuisance regression.
        observed, _ = working_response(study)
    return study.a - out[:, 0], observed - out[:, 1], np.mean(avg, axis=0)


def heterogeneous(lib, r, s):
    """Soft selection by residualized treatment-outcome association."""
    n = len(r)
    w = r * r
    intercept = r @ s / w.sum()
    x = lib.terms[:n]
    rows = lib.terms[n:]
    if not x.shape[1]:
        return np.full(len(rows), intercept)
    center = w @ x / w.sum()
    z = np.asfortranarray(x - center)
    design = z * r[:, None]
    info = np.einsum("ij,ij->j", design, design)
    response = s - intercept * r
    var = max(1.0e-10, response @ response / n)
    scale2 = var * np.array([0.08, 0.25, 0.55])[:, None] ** 2
    prior = np.log(lib.prior / len(scale2))
    g = np.zeros(len(info))
    for _ in range(2):
        signal = design.T @ response
        meat = (design * design).T @ (response * response)
        robust = np.maximum(meat / np.maximum(1.0e-12, info), var)
        slope = signal * (scale2 / (robust + scale2 * info))
        logw = prior + 0.5 * (signal * slope / robust - np.log1p(info * scale2 / robust))
        m = max(0.0, logw.max())
        pr = np.exp(logw - m)
        b = (pr * slope).sum(0) / (pr.sum() + (2.0 - lib.prior.sum()) * np.exp(-m))
        g += b
        response -= design @ b
    return intercept + (rows - center) @ g


def predict(study, lib):
    r, s, marginal = residualize(study)
    e, m = marginal.T
    tau = heterogeneous(lib, r, s)
    return np.column_stack((m - e * tau, m + (1.0 - e) * tau)), r, s
