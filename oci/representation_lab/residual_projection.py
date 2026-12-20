"""Re-estimate the size of treatment differences using held-out factual responses.

Every base prediction for a context patient, including the two functions
used in the residuals, is fitted without that patient's response or assignment.
The projections consume only these predictions and observations. Query
predictions average applications of the same fold fits on new measurements.
"""

from dataclasses import dataclass, replace

import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.model_selection import KFold

from oci.estimator_lab import adaptive, censor, network
from oci.estimator_lab.candidates import make_library
from oci.estimator_lab.pseudo import working_response

METHODS = (
    "reference",
    "bag",
    "trees",
    "fixed",
    "shift",
    "scale",
    "project",
    "overlap",
    "half",
)


@dataclass(frozen=True)
class Forecast:
    p: np.ndarray
    m: np.ndarray
    hybrid: np.ndarray
    trees: np.ndarray

    def __post_init__(self):
        n = len(self.p)
        if (
            not n
            or self.p.shape != (n,)
            or self.m.shape != (n,)
            or self.hybrid.shape != (n, 2)
            or self.trees.shape != (n, 2)
            or self.p.min() <= 0
            or self.p.max() >= 1
            or not all(np.isfinite(v).all() for v in self.arrays())
        ):
            raise ValueError("invalid fold predictions")

    def arrays(self):
        return self.p, self.m, self.hybrid, self.trees

    def contrasts(self):
        return np.column_stack([m[:, 1] - m[:, 0] for m in (self.hybrid, self.trees)])

    def marginal(self):
        # Predictions of E[Y|X] from the direct fit and both two-arm models.
        pair = np.column_stack([self.hybrid[:, 0], self.trees[:, 0]])
        return np.column_stack([self.m, pair + self.p[:, None] * self.contrasts()])


@dataclass(frozen=True)
class Combination:
    offset: float
    weight: np.ndarray

    def apply(self, z):
        return self.offset + z @ self.weight


def triangle(z, y, *, multiplier=None, importance=None):
    """Minimize sum h*(y-r*(c+b*x+d*z))^2 with b,d>=0 and b+d<=1.

    Include an unconstrained intercept inside the fitted contrast. Project
    this column away in the weighted design, then try the unconstrained
    solution and the three edges. Works on singular problems as well.
    """
    n = len(y)
    r = np.ones(n) if multiplier is None else multiplier
    h = np.ones(n) if importance is None else importance
    if (
        z.shape != (n, 2)
        or y.shape != (n,)
        or r.shape != (n,)
        or h.shape != (n,)
        or not n
        or not all(np.isfinite(v).all() for v in (z, y, r, h))
        or h.min() <= 0
    ):
        raise ValueError("invalid projection")
    mass = h * r * r
    info = mass.sum()
    if info <= np.finfo(float).eps:
        raise ValueError("no treatment information")
    base = h * r @ y / info
    level = mass @ z / info
    w = np.sqrt(h)
    x = (z - level) * (w * r)[:, None]
    u = w * (y - r * base)
    beta = np.linalg.lstsq(x, u, rcond=1.0e-11)[0]
    choices = []
    if beta.min() >= 0 and beta.sum() <= 1:
        choices.append(beta)
    a, b, c = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    for start, end in ((a, b), (a, c), (b, c)):
        diff = x @ (end - start)
        energy = diff @ diff
        fraction = (
            0.0
            if energy == 0.0
            else float(np.clip(diff @ (u - x @ start) / energy, 0.0, 1.0))
        )
        choices.append(start + fraction * (end - start))
    best = min(choices, key=lambda v: np.sum((u - x @ v) ** 2))
    return Combination(float(base - level @ best), best)


def mean_fit(oof, y):
    level = oof.marginal()
    return triangle(level[:, 1:] - level[:, :1], y - level[:, 0])


def contrast_fit(oof, a, y, *, overlap=False):
    """Fit 0, unscaled, shrunk and two-candidate contrast shapes.

    At the true propensity, inverse variance weighting targets the full
    population even if the other nuisance regression is misspecified.
    """
    if a.shape != oof.p.shape or y.shape != a.shape or not np.isin(a, [0.0, 1.0]).all():
        raise ValueError("expected one assignment and observed response per patient")
    z = oof.contrasts()
    r = a - oof.p
    u = y - oof.m
    h = np.ones(len(a)) if overlap else 1.0 / (oof.p * (1.0 - oof.p))
    mass = h * r * r
    base = (h * r @ u) / mass.sum()
    level = mass @ z / mass.sum()
    x = r * (z[:, 0] - level[0])
    den = (h * x) @ x
    f = 0.0 if den == 0.0 else float(np.clip((h * x) @ (u - r * base) / den, 0.0, 1.0))
    result = {
        k: Combination(float(base - level[0] * v), np.array([v, 0.0]))
        for k, v in (("fixed", 0.0), ("shift", 1.0), ("scale", f))
    }
    result["project"] = triangle(z, u, multiplier=r, importance=h)
    return result


def transform(fold, mean, contrast):
    """Keep the fitted marginal mean under the estimated treatment policy."""
    level = fold.marginal()
    m = level[:, 0] + mean.apply(level[:, 1:] - level[:, :1])
    tau = contrast.apply(fold.contrasts())
    control = m - fold.p * tau
    return np.column_stack([control, control + tau])


def apply(oof, a, y, target, reference, *, bounded):
    """Apply the same calibration to each fold and average arm predictions."""
    if not target or any(len(x.p) != len(reference) for x in target):
        raise ValueError("missing predictions for new patients")
    m = mean_fit(oof, y)
    directions = contrast_fit(oof, a, y)
    directions["overlap"] = contrast_fit(oof, a, y, overlap=True)["project"]
    estimates = {
        "reference": reference,
        "bag": np.mean([q.hybrid for q in target], axis=0),
        "trees": np.mean([q.trees for q in target], axis=0),
    }
    for key, d in directions.items():
        estimates[key] = np.mean([transform(q, m, d) for q in target], axis=0)
    raw = estimates["project"]
    if bounded:
        estimates = {k: v.clip(0.0, 1.0) for k, v in estimates.items()}
    estimates["half"] = 0.5 * (estimates["reference"] + estimates["project"])
    if set(estimates) != set(METHODS) or any(
        z.shape != (len(reference), 2) or not np.isfinite(z).all()
        for z in estimates.values()
    ):
        raise ValueError("invalid predictions")
    w = directions["project"].weight
    return estimates, {
        "mean_hybrid": float(m.weight[0]),
        "mean_trees": float(m.weight[1]),
        "scale": float(directions["scale"].weight[0]),
        "hybrid": float(w[0]),
        "trees": float(w[1]),
        "selected": float(np.mean(np.minimum(oof.p, 1.0 - oof.p) < 0.10)),
        "boundary": float(np.mean(estimates["project"] != raw)),
    }


def treatment_forecast(s, model):
    pred = network.predict(s, model)
    return np.column_stack([pred["mu0"], pred["mu1"]]) / s.unit


def fit(s, model):
    """Fit on one part and predict on its query rows only."""
    hybrid = treatment_forecast(s, model)
    y, support, _ = adaptive._signal(s)
    if not all(support):
        raise ValueError("insufficient treatment follow-up in training portion")
    # Identical capacity and penalties for both treatment arms and pooled
    # regression. A continuous response scale factor cancels in leaf fits.
    options = {
        "max_iter": 80,
        "max_leaf_nodes": 7,
        "learning_rate": 0.08,
        "min_samples_leaf": 25,
        "l2_regularization": 4.0,
        "early_stopping": False,
        "random_state": 21,
    }
    p = (
        HistGradientBoostingClassifier(**options)
        .fit(s.x, s.a)
        .predict_proba(s.query)[:, 1]
    )

    def regression(mask):
        return (
            HistGradientBoostingRegressor(**options)
            .fit(s.x[mask], y[mask])
            .predict(s.query)
        )

    return Forecast(
        p.clip(0.035, 0.965),
        regression(slice(None)),
        hybrid,
        np.column_stack([regression(s.a == arm) for arm in (0, 1)]),
    )


def outcomes(s, train, held):
    """Convert only the held factual follow-up to comparable unit-horizon time.

    Fit censoring and event rates on the complementary patients. This
    transformation uses the actual assigned treatment on the held rows
    and never enters a held-row forecast.
    """
    if s.outcome != "rmst":
        return s.y[held].copy()
    time = s.y / s.unit
    loss = (time < 1.0) & (s.event == 0)
    sub = s.split(train, held)
    risk, support = working_response(sub)
    if not all(support):
        raise ValueError("insufficient follow-up on complementary patients")
    follow = loss[train] - time[train] * loss[train].sum() / max(
        0.01, time[train].sum()
    )
    # No held treatment, response or follow-up in feature selection.
    rates = []
    for proxy, indicator in ((risk, s.event), (follow, loss)):
        terms = make_library(sub, proxy, order=2, limit=16).terms
        rate = np.empty((len(held), 6))
        for arm in (0, 1):
            tr = np.flatnonzero(sub.a == arm)
            idx = np.flatnonzero(s.a[held] == arm)
            if len(idx):
                rate[idx] = censor._hazards(
                    terms[tr],
                    terms[sub.n + idx],
                    time[train[tr]],
                    indicator[train[tr]],
                    6,
                )
        rates.append(rate)
    corrected = censor.adjusted(time[held], s.event[held], *rates)[0]
    if not loss[train].any():
        # With complete follow-up in training, the fitted censoring rate
        # is zero. For a held patient observed to the endpoint this reduces
        # exactly to observed restricted time.
        known = ~loss[held]
        corrected[known] = time[held[known]]
    return corrected


def fold_inputs(s, train, held):
    sub = s.split(train, held)
    return replace(sub, query=np.vstack([sub.query, s.query]))


def crossfit(s, model):
    rows = np.arange(s.n)
    fields = [np.empty(s.n), np.empty(s.n), np.empty((s.n, 2)), np.empty((s.n, 2))]
    y = np.empty(s.n)
    views = []
    for train, held in KFold(3, shuffle=True, random_state=918261).split(rows):
        part = fold_inputs(s, train, held)
        batch = fit(part, model)
        for store, values in zip(fields, batch.arrays(), strict=True):
            store[held] = values[: len(held)]
        views.append(Forecast(*(v[len(held) :] for v in batch.arrays())))
        y[held] = outcomes(s, train, held)
    return Forecast(*fields), y, views


def predict(study, model):
    """Study contains only factual observations and new measurements."""
    reference = treatment_forecast(study, model)
    oof, y, target = crossfit(study, model)
    estimates, info = apply(
        oof, study.a, y, target, reference, bounded=study.outcome != "continuous"
    )
    return {k: v * study.unit for k, v in estimates.items()}, info
