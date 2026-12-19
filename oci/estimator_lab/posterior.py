"""Exploratory correction for treatment decisions informed by hidden factors.

Inputs are learned posterior sign means for interchangeable anonymous
binary features. The design assumes they are calibrated and conditionally
independent and uses a three-way response dictionary. It is deliberately
separate from general inference. No simulated response law or data from
future patients are used in the fit.
"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .pseudo import working_response

GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


def products(z, terms):
    out = np.ones((len(z), len(terms)), dtype=float, order="F")
    for j, key in enumerate(terms):
        for k in key:
            out[:, j] *= z[:, k]
    return out


@dataclass
class Observations:
    values: np.ndarray
    terms: tuple
    dictionary: np.ndarray
    penalty: np.ndarray

    @classmethod
    def from_means(cls, values):
        z = np.asarray(values, dtype=float)
        if z.ndim != 2 or not np.isfinite(z).all() or (abs(z) > 1.0).any() or z.shape[1] > 32:
            raise ValueError("use up to 32 posterior sign means per patient")
        terms = tuple(s for order in range(1, 4) for s in combinations(range(z.shape[1]), order))
        # A multiplicity penalty by order. The fitting procedure can look
        # directly at a triple even if no simpler product has evidence.
        count = np.bincount([len(s) for s in terms], minlength=4)
        penalty = np.array([2.0 * np.log(20 * count[len(s)]) for s in terms])
        return cls(z, terms, products(z, terms), penalty)


def correction(values, terms, assignment, coefficients):
    """Covariance of a product and a latent treatment surface, given the record.

    For a sign, its square is one. Shared coordinates cancel in a
    product. Terms that do not intersect make no contribution.
    """
    m = products(values, terms)
    out = np.zeros_like(m)
    source = products(values, assignment)
    for j, u in enumerate(assignment):
        choose = [i for i, t in enumerate(terms) if not set(t).isdisjoint(u)]
        if choose:
            diff = [tuple(sorted(set(terms[i]).symmetric_difference(u))) for i in choose]
            out[:, choose] += coefficients[j] * (
                products(values, diff) - source[:, j, None] * m[:, choose]
            )
    return out


def solve(x, y):
    v = x.T @ x
    a = np.linalg.pinv(v, hermitian=True, rcond=1.0e-9)
    b = a @ (x.T @ y)
    return b, y - x @ b, a


def terms_for_response(obs, y, base, force=(), *, treatment=None, steps=10):
    """Forward regression including any forced prognostic adjustment.

    Use the full product dictionary to score a new term. Compare both
    average effects and variation in the response contrast at each step.
    """
    x = obs.dictionary
    p = x.shape[1]
    selected = list(force)
    factors = [np.ones(len(y))]
    penalties = [obs.penalty]
    if treatment is not None:
        factors.append(treatment)
        penalties.append(obs.penalty + 1.5)
    threshold = np.concatenate(penalties)
    if not p:
        return [], np.linalg.lstsq(base, y, rcond=None)[0]
    n = len(x)
    norm = []
    for r in factors:
        m = x.T @ r
        norm.append(np.maximum(1.0e-7, np.einsum("ij,ij,i->j", x, x, r * r) - m * m / n))
    norms = np.concatenate(norm)
    fresh = np.ones_like(norms, dtype=bool)
    design = np.column_stack([base, x[:, selected]]) if selected else base
    b, residual, _ = solve(design, y)
    for _ in range(steps):
        var = float(np.mean(residual**2))
        if var < 1.0e-14:
            break
        scores = np.concatenate([x.T @ (r * residual) for r in factors])
        improvement = scores**2 / (var * norms) - threshold
        fresh[selected] = False
        j = int(np.argmax(np.where(fresh, improvement, -np.inf)))
        if not fresh[j] or improvement[j] <= 0.0:
            break
        selected.append(j)
        design = np.column_stack([design, x[:, j % p] * factors[j // p]])
        b, residual, _ = solve(design, y)
    return selected, b


@dataclass
class Selection:
    obs: Observations
    arm: np.ndarray
    terms: list
    intercept: float
    coefficients: np.ndarray
    propensity: np.ndarray

    @classmethod
    def fit(cls, obs, arm):
        a = np.asarray(arm, dtype=float)
        n = len(a)
        if (
            n < 24
            or len(obs.values) != n
            or not np.isin(a, [0, 1]).all()
            or min(sum(a), n - sum(a)) < 6
        ):
            raise ValueError("need both treatments and sufficient observations")
        selected, b = terms_for_response(obs, a, np.ones((n, 1)), steps=8)
        intercept = float(np.clip(b[0], 0.01, 0.99))
        # Enforce a valid conditional assignment probability even for a
        # combination of latent signs absent from this study.
        amplitude = 0.98 * min(intercept, 1.0 - intercept)
        beta = b[1:] * min(1.0, amplitude / max(1.0e-8, np.abs(b[1:]).sum()))
        propensity = intercept + obs.dictionary[:, selected] @ beta
        return cls(obs, a, selected, intercept, beta, propensity)


def corrected_design(sel, selected):
    obs = sel.obs
    p = obs.dictionary.shape[1]
    subset = [obs.terms[j % p] for j in selected]
    shared = [obs.terms[j] for j in sel.terms]
    base = products(obs.values, subset)
    delta = correction(obs.values, subset, shared, sel.coefficients)
    # Conditional on the treatment actually received, the adjustment
    # has opposite signs for the two arms. A new patient's feature
    # distribution must never be conditioned on assignment.
    weight = np.where(sel.arm == 1, 1.0 / sel.propensity, -1.0 / (1.0 - sel.propensity))
    return base, delta * weight[:, None], subset


def design(x, arm, interactions):
    a = arm - 0.5
    return np.column_stack(
        [np.ones(len(a)), a, x * np.where(interactions[None, :], a[:, None], 1.0)]
    )


def infer(sel, y, query):
    obs = sel.obs
    t = sel.arm
    y = np.asarray(y, dtype=float)
    q = np.asarray(query, dtype=float)
    if (
        y.shape != (len(t),)
        or not np.isfinite(y).all()
        or q.ndim != 2
        or not len(q)
        or q.shape[1] != obs.values.shape[1]
        or not np.isfinite(q).all()
        or (abs(q) > 1).any()
    ):
        raise ValueError("invalid observed response or new records")
    selected, _ = terms_for_response(
        obs, y, np.column_stack([np.ones(len(t)), t - 0.5]), force=sel.terms, treatment=t - 0.5
    )
    base, delta, subset = corrected_design(sel, selected)
    interactions = np.asarray(selected, dtype=int) >= len(obs.terms)
    target = products(q, subset)
    query0 = design(target, np.zeros(len(q)), interactions)
    query1 = design(target, np.ones(len(q)), interactions)
    result = []
    loss = []
    for weight in GRID:
        x = design(base + weight * delta, t, interactions)
        b, r, precision = solve(x, y)
        # Approximate deleted prediction loss for a common fixed support.
        # Selection and propensity estimation use the full context, so
        # this is a preference heuristic, not honest validation.
        leverage = np.einsum("ij,ij->i", x @ precision, x)
        mse = np.mean((r / np.maximum(0.05, 1.0 - leverage)) ** 2)
        loss.append(mse)
        result.append(np.column_stack([query0 @ b, query1 @ b]))
    cost = np.log(np.maximum(loss, 1.0e-14))
    w = np.exp(-0.5 * len(y) * (cost - cost.min()))
    w /= w.sum()
    return {
        "reports": result[0],
        "latent": result[-1],
        "adaptive": np.einsum("k,kij->ij", w, np.asarray(result)),
    }, w


def predict(study, *, prepared=None):
    """Score one posterior-mean study. Survival requires armwise independent censoring."""
    obs = Observations.from_means(study.x) if prepared is None else prepared
    if not np.array_equal(obs.values, study.x):
        raise ValueError("different records")
    sel = Selection.fit(obs, study.a)
    y, support = working_response(study)
    if not all(support):
        raise ValueError("unsupported survival horizon")
    out, w = infer(sel, y, study.query)
    if study.outcome != "continuous":
        out = {k: v.clip(0.0, 1.0) * study.unit for k, v in out.items()}
    return out, w
