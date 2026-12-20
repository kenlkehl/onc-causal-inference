"""Learn a convex mixture from randomized observations in other studies.

No response model, simulation label, population identity or query outcome
is needed to apply a learned mixture to a new study. The two original
forecasts and the new study's treatment and follow-up records suffice.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog, minimize

from oci.estimator_lab.pseudo import working_response

from . import curve_mixer

RULES = (
    "base",
    "curves",
    "adaptive",
    "assignment",
    "response",
    "interaction",
    "midpoint_only",
    "contrast_only",
    "separate",
    "adjusted",
)
K = len(RULES)
PENALTY = 0.01


def reference():
    out = np.zeros(K)
    out[:2] = 0.5
    return out


@dataclass(frozen=True)
class Evidence:
    assignment: float
    response: float
    interaction: float
    pooled: float

    def coefficients(self):
        a, y, d, all_scores = (
            self.assignment,
            self.response,
            self.interaction,
            self.pooled,
        )
        if not all(0.0 <= x <= 1.0 for x in (a, y, d, all_scores)):
            raise ValueError("invalid evidence")
        return np.array(
            [
                [0.0, 0.0],
                [1.0, 1.0],
                [all_scores, all_scores],
                [a, a],
                [y, y],
                [d, d],
                [1.0, 0.0],
                [0.0, 1.0],
                [y, d],
                [max(a, y), max(a, d)],
            ]
        )


def evidence(panel, study):
    """Evidence in the *context only*, before examining the new patients.

    Decompose the original curve mixer into partial associations
    with treatment, with outcomes and with outcome heterogeneity.
    """
    fallback = Evidence(0.5, 0.5, 0.5, 0.5)
    if study.n != len(panel.basis):
        raise ValueError("different support")
    if panel.v.shape[1] == 0 or study.n - panel.basis.shape[1] < 64:
        return fallback
    y, supported = working_response(study)
    if not all(supported):
        raise ValueError("inadequate follow-up")
    r = curve_mixer.residual(study.a, panel.basis)
    norm = np.linalg.norm(r)
    if norm < 1.0e-7:
        return fallback
    d = r / norm
    err = curve_mixer.residual(y - y.mean(), panel.basis)
    err -= d * (d @ err)
    if err.std() > 1.0e-7 * y.std():
        err /= err.std()
    else:
        err.fill(0.0)
    v = panel.v - d[:, None] * (d @ panel.v)
    h = panel.leverage + d**2
    z = np.stack(
        [
            curve_mixer.scores(panel.v, r, panel.leverage),
            curve_mixer.scores(v, err, h),
            curve_mixer.scores(panel.v, r * err, h),
        ]
    )
    return Evidence(*(curve_mixer.mixture(x) for x in z), curve_mixer.mixture(z))


def candidates(before, after, info, *, limit=None):
    """Rows, arms and rules. Weights depend only on the supplied evidence."""
    a, b = np.asarray(before, float), np.asarray(after, float)
    if (
        a.ndim != 2
        or a.shape[1] != 2
        or a.shape != b.shape
        or not len(a)
        or not np.isfinite([a, b]).all()
    ):
        raise ValueError("need aligned predictions in both arms")
    if limit is not None and (
        not np.isfinite(limit)
        or limit <= 0.0
        or min(a.min(), b.min()) < 0.0
        or max(a.max(), b.max()) > limit
    ):
        raise ValueError("invalid prediction bounds")
    coeff = info.coefficients()
    delta = b - a
    part = delta.mean(1)[:, None] * coeff[:, 0]
    half = (delta[:, 1] - delta[:, 0])[:, None] * (0.5 * coeff[:, 1])
    raw = np.stack([a[:, 0, None] + part - half, a[:, 1, None] + part + half], axis=1)
    raw[:, :, 0] = a
    raw[:, :, 1] = b
    return raw if limit is None else np.clip(raw, 0.0, limit)


def combine(cube, alpha):
    w = np.asarray(alpha, dtype=float)
    if (
        w.shape != (K,)
        or not np.isfinite(w).all()
        or np.any(w < 0.0)
        or abs(w.sum() - 1.0) > 1.0e-9
        or cube.ndim != 3
        or cube.shape[1:] != (2, K)
        or not len(cube)
        or not np.isfinite(cube).all()
    ):
        raise ValueError("expected a convex mixture")
    # Compute the weighted mean in the hull of the arm forecasts even at
    # floating point boundaries.
    return np.clip(cube @ (w / w.sum()), cube.min(2), cube.max(2))


@dataclass(frozen=True)
class Loss:
    """Quadratic excess risk w'Qw - 2 w'b against the equal blend."""

    gram: np.ndarray
    linear: np.ndarray

    def __post_init__(self):
        q, b = self.gram, self.linear
        if (
            q.shape != (K, K)
            or b.shape != (K,)
            or not np.isfinite(q).all()
            or not np.isfinite(b).all()
            or not np.allclose(q, q.T, rtol=1.0e-9, atol=1.0e-12)
            or np.linalg.eigvalsh(q)[0] < -1.0e-9 * (1.0 + np.trace(q))
        ):
            raise ValueError("invalid loss moments")

    def value(self, w):
        return float(w @ self.gram @ w - 2.0 * (w @ self.linear))


def average(records):
    records = list(records)
    if not records:
        raise ValueError("no randomized studies")
    return Loss(
        np.mean([u.gram for u in records], axis=0),
        np.mean([u.linear for u in records], axis=0),
    )


def pilot_loss(cube, assigned, outcomes, scale):
    """Unbiased quadratic differences for a 1:1 Bernoulli randomized pilot.

    Every pilot patient must be distinct from the study fitting sample.
    This interface accepts one fully observed outcome per patient, including
    restricted survival time when follow-up is complete through the horizon.
    The scale must have been fixed independently of pilot outcomes.
    """
    center = combine(cube, reference())
    n = len(cube)
    a = np.asarray(assigned)
    y = np.asarray(outcomes, float)
    if (
        a.shape != (n,)
        or not np.isin(a, [0, 1]).all()
        or y.shape != (n,)
        or not np.isfinite(y).all()
        or not 0.0 < scale < np.inf
    ):
        raise ValueError("expected one randomized treatment and outcome per patient")
    ix = np.arange(n), a.astype(int)
    # A single observed residual. The expected two-vector conditional on
    # both potential-outcome means equals their error relative to the anchor.
    observed = np.zeros((n, 2), dtype=float)
    observed[ix] = 2.0 * (y - center[ix]) / scale
    displacement = (cube - center[:, :, None]) / scale
    effect = displacement[:, 1] - displacement[:, 0]
    err = observed[:, 1] - observed[:, 0]
    # Fit average arm MSE + effect MSE + mean-effect error + average
    # arm calibration error using fixed groups of anchor predictions.
    m = effect.mean(0)
    q = effect.T @ effect / n + np.outer(m, m)
    b = effect.T @ err / n + m * err.mean()
    for j in range(2):
        x = displacement[:, j]
        r = observed[:, j]
        q += (0.5 / n) * (x.T @ x)
        b += (0.5 / n) * (x.T @ r)
        cuts = np.unique(np.quantile(center[:, j], np.arange(1, 10) / 10.0))
        groups = np.searchsorted(cuts, center[:, j])
        for k in np.unique(groups):
            keep = groups == k
            avg = x[keep].mean(0)
            w = 0.5 * keep.mean()
            q += w * np.outer(avg, avg)
            b += w * avg * r[keep].mean()
    return Loss(q, b)


@dataclass(frozen=True)
class Solution:
    weights: np.ndarray
    worst: float
    gap: float


def fixed(moments):
    """Minimize the pooled loss with one constant weight on trajectories."""
    scores = average(moments)
    d = np.zeros(K)
    d[:2] = [-1.0, 1.0]
    scale = float(d @ scores.gram @ d)
    w = reference()
    if scale > 1.0e-20:
        w += d * np.clip((d @ scores.linear) / scale, -0.5, 0.5)
    return Solution(w, scores.value(w), 0.0)


def solve(moments, *, robust=False):
    """Minimize mean or worst-population pilot excess, with a certificate.

    An epigraph gives linear constraints in the auxiliary scalar and convex
    constraints in the mixture. At the fitted point, minimize the maximum
    of the supporting planes on the simplex. This LP lower bounds the optimum.
    """
    blocks = list(moments)
    common = average(blocks)
    norm = np.trace(common.gram) / K
    start = reference()
    if norm <= 1.0e-20:
        return Solution(start, 0.0, 0.0)
    used = blocks if robust else [common]
    q = np.stack([u.gram for u in used]) / norm
    b = np.stack([u.linear for u in used]) / norm

    def objective(w):
        s = w - start
        return np.einsum("j,ijk,k->i", w, q, w) - 2.0 * (b @ w) + PENALTY * (s @ s)

    def slope(w):
        return 2.0 * (q @ w - b + PENALTY * (w - start))

    eq = np.r_[np.ones(K), 0.0]
    col = np.ones(len(used))
    target = np.r_[np.zeros(K), 1.0]
    specs = [
        {"type": "eq", "fun": lambda v: eq @ v - 1.0, "jac": lambda v: eq},
        {
            "type": "ineq",
            "fun": lambda v: v[-1] - objective(v[:-1]),
            "jac": lambda v: np.column_stack([-slope(v[:-1]), col]),
        },
    ]
    bounds = [(0.0, 1.0)] * K + [(None, None)]
    opt = minimize(
        lambda v: v[-1],
        np.r_[start, 0.0],
        jac=lambda v: target,
        method="SLSQP",
        bounds=bounds,
        constraints=specs,
        options={"ftol": 1.0e-12, "maxiter": 500},
    )
    w = np.maximum(opt.x[:-1], 0.0)
    if not np.isfinite(w).all() or w.sum() < 1.0e-9:
        raise ArithmeticError("no finite weights")
    w /= w.sum()
    risk = objective(w)
    grad = slope(w)
    lower = linprog(
        target,
        A_ub=np.column_stack([grad, -col]),
        b_ub=grad @ w - risk,
        A_eq=eq[None, :],
        b_eq=np.asarray([1.0]),
        bounds=bounds,
        method="highs",
    )
    if not lower.success:
        raise ArithmeticError("no optimality certificate")
    err = risk.max() - lower.fun
    if err > 2.0e-6 or err < -2.0e-6 or risk.max() > 2.0e-6:
        raise ArithmeticError(f"uncertified optimum {err} {opt.message}")
    return Solution(w, float(risk.max() * norm), float(max(0.0, err)))
