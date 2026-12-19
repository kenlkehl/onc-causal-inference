"""Use context outcomes to compare two estimates of within-study variation.

No candidate sees the held-out patient's assignment or outcome when making
its prediction. Outcome and propensity residuals come from the same folds.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.special import softmax
from sklearn.model_selection import StratifiedKFold

from oci.estimator_lab import adaptive, network
from oci.estimator_lab.adjustment import crossfit

from . import contrast_kernel


@dataclass
class Readout:
    prediction: np.ndarray  # frozen two-arm predictions on context and query
    deviations: np.ndarray  # two scalar contrast candidates, per patient
    assignment_residual: np.ndarray
    outcome_residual: np.ndarray


def read(study, model, groups):
    full = replace(study, query=np.vstack([study.x, study.query]))
    bank = adaptive.candidates(full)
    if not all(bank.support):
        raise ValueError("unsupported follow-up")
    base = network.combine(full, bank, network.channel_weights(bank.features, model))
    y, support, _ = adaptive._signal(study)
    if not all(support):
        raise ValueError("unsupported follow-up")
    adj = crossfit(study, y)
    alt = contrast_kernel.estimate(study, adj, groups)["source"].coefficient
    direction = np.column_stack([base[:, 1] - base[:, 0], alt])
    direction -= direction[: study.n].mean(0)
    return Readout(base, direction, adj.r, adj.u * study.unit)


@dataclass
class Trial:
    base: np.ndarray
    candidates: np.ndarray
    held: np.ndarray
    r: np.ndarray
    u: np.ndarray
    fold: np.ndarray


def gather(study, model, groups):
    if min(study.a.sum(), study.n - study.a.sum()) < 8:
        raise ValueError("nested fitting needs at least eight patients per arm")
    n = study.n
    full = read(study, model, groups)
    held = np.full((n, 2), np.nan)
    fold = np.full(n, -1)
    # Same split as adjustment.crossfit. The two held effect predictions
    # are trained exclusively on the remaining training participants.
    for j, (train, test) in enumerate(
        StratifiedKFold(3, shuffle=True, random_state=5012).split(study.x, study.a)
    ):
        left = study.split(train, test)
        candidate = read(left, model, groups)
        held[test] = candidate.deviations[len(train) :]
        fold[test] = j
    if np.any(fold < 0) or not np.isfinite(held).all():
        raise ValueError("incomplete cross-fitting")
    return Trial(
        full.prediction,
        full.deviations,
        held,
        full.assignment_residual,
        full.outcome_residual,
        fold,
    )


def orthogonal(y, r, d, fold):
    """Project out one unpenalized level within each validation fold."""
    n = len(y)
    if (
        np.shape(y) != (n,)
        or np.shape(r) != (n,)
        or np.shape(d) != (n, 2)
        or np.shape(fold) != (n,)
        or not all(np.isfinite(a).all() for a in (r, y, d, fold))
        or n < 3
    ):
        raise ValueError("need two finite patient contrasts and aligned residuals")
    x = r[:, None] * d
    v = y.copy().astype(float)
    for g in np.unique(fold):
        ix = fold == g
        w = r[ix]
        info = w @ w
        if info < 1.0e-12:
            raise ValueError("no residual variation")
        x[ix] -= np.outer(w, (w @ x[ix]) / info)
        v[ix] -= w * ((w @ v[ix]) / info)
    return v, x


def blend(v, x, temperature=2.0):
    """Out-of-fold evidence for several amounts of movement towards the challenger.

    Return contrast weights. They sum to one and never invert the ordering
    of both candidates simultaneously.
    """
    errors = v - x[:, 0]
    q = x[:, 1] - x[:, 0]
    h = q @ q
    if h < 1.0e-14:
        return np.array([1.0, 0.0])
    grid = np.array([0.0, 0.125, 0.25, 0.50, 0.75, 1.0])
    score = q @ errors
    variance = max(1.0e-16, np.mean(errors**2), ((q * errors) @ (q * errors)) / h)
    rel = (grid * score - 0.5 * grid**2 * h) / (variance * temperature)
    mass = np.array([0.5, 0.1, 0.1, 0.1, 0.1, 0.1])
    step = softmax(rel + np.log(mass)) @ grid
    return np.array([1.0 - step, step])


def slope(v, x, d, which="joint", temperature=2.0):
    """Allow a change of scale, as well as a choice between candidates.

    Center on the current predictor. Put 50% prior mass at no change and
    marginalize over four scales for deviations in residual-noise units.
    A small scale floor limits amplification of a nearly constant fit.
    """
    base = np.array([1.0, 0.0])
    err = v - x[:, 0]
    sigma = np.sqrt(np.mean(err**2))
    if sigma < 1.0e-10:
        return base
    # Two possible correction directions. The second is relative to the
    # current personalized prediction, avoiding duplicate directions.
    basis = np.array([[1.0, -1.0], [0.0, 1.0]])
    if which == "scale":
        basis = basis[:, :1]
    elif which != "joint":
        raise ValueError("unrecognized slope model")
    sd = np.std(d @ basis, axis=0)
    basis = basis * (sigma / np.sqrt(sd**2 + (0.015 * sigma) ** 2))
    q = x @ basis
    gram = q.T @ q
    strength = np.maximum(np.diag(gram), 1.0e-14)
    s2 = max(sigma**2, np.max((err * err) @ (q * q) / strength))
    scale = s2 * temperature
    g = (q.T @ err) / scale
    h = gram / scale
    coef = [base]
    logmass = [np.log(0.5)]
    for width in (0.05, 0.10, 0.20, 0.40):
        cov = np.eye(len(g)) + width**2 * h
        beta = np.linalg.solve(cov, g) * width**2
        evidence = 0.5 * (g @ beta - np.linalg.slogdet(cov)[1])
        logmass.append(np.log(0.125) + evidence)
        coef.append(base + basis @ beta)
    return softmax(logmass) @ np.stack(coef)


def weights(t):
    v, x = orthogonal(t.u, t.r, t.held, t.fold)
    return {
        "locked": np.array([1.0, 0.0]),
        "alternative": np.array([0.0, 1.0]),
        "blend": blend(v, x),
        "blend_full": blend(v, x, temperature=1.0),
        "slope": slope(v, x, t.held, "scale"),
        "joint": slope(v, x, t.held),
        "joint_full": slope(v, x, t.held, temperature=1.0),
    }


def predict(study, t):
    n = study.n
    if (
        t.base.shape != t.candidates.shape
        or t.base.shape != (n + len(study.query), 2)
        or len(t.u) != n
        or not np.isfinite(t.candidates).all()
        or not np.isfinite(t.base).all()
    ):
        raise ValueError("inconsistent fit")
    for name, w in weights(t).items():
        delta = t.candidates @ (w - np.array([1.0, 0.0]))
        arms = t.base[n:] + (delta[n:] - delta[:n].mean())[:, None] * np.array([-0.5, 0.5])
        if study.outcome != "continuous":
            arms = arms.clip(0.0, study.unit)
        yield name, arms, w
