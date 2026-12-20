"""Factual evidence for adding repeated measurements to treatment estimation.

The study-level weight is a predictive heuristic. Its normal working score
is not a hypothesis test, a causal identification claim, or a calibrated
posterior. None of the steps sees a query outcome or a target effect.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logsumexp

from oci.estimator_lab.pseudo import working_response


def columns(x):
    """Center and scale observed entries. Give missing entries zero residual."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or len(x) < 2 or not x.shape[1] or np.isinf(x).any():
        raise ValueError("invalid context")
    valid = np.isfinite(x)
    sums = np.where(valid, x, 0).sum(0)
    offset = sums / np.maximum(1, valid.sum(0))
    z = np.where(valid, x - offset, 0.0)
    scale = np.sqrt((z**2).mean(0))
    keep = scale > 0
    return z[:, keep] / scale[keep]


def span(x):
    """Orthonormal basis for well supported linear directions including a constant."""
    u = columns(x)
    n = len(u)
    intercept = np.ones((n, 1)) / np.sqrt(n)
    if u.shape[1] == 0:
        return intercept
    # Work with the smaller matrix, including when there are many duplicates.
    if u.shape[1] < n:
        values, r = np.linalg.eigh(u.T @ u)
        take = values > 1.0e-8 * values[-1]
        directions = u @ (r[:, take] / np.sqrt(values[take]))
    else:
        values, v = np.linalg.eigh(u @ u.T)
        directions = v[:, values > 1.0e-8 * values[-1]]
    return np.column_stack((intercept, directions))


def residual(x, basis):
    return x - basis @ (basis.T @ x)


def scores(x, y, leverage):
    """Self-normalized partial associations with a leverage correction."""
    q = x * y[:, None]
    var = np.sum(q**2 / (1 - np.minimum(leverage, 1.0 - 1.0e-8))[:, None], axis=0)
    return np.divide(
        q.sum(0), np.sqrt(var), out=np.zeros_like(var), where=var > 1.0e-16
    )


def mixture(z):
    """Equal prior weight on the old model and a single shifted score model.

    Under the latter the index of the shifted score is uniform and its
    standardized mean has working N(0, 4^2) variation. For a standard
    normal null the one-coordinate density ratio is available in closed form.
    """
    z = np.asarray(z, dtype=float)
    if not np.isfinite(z).all():
        raise ValueError("undefined partial association")
    if not z.size:
        return 0.5
    bf = 0.5 * ((16 / 17) * z**2 - np.log(17))
    return float(expit(logsumexp(bf) - np.log(z.size)))


@dataclass(frozen=True)
class Support:
    """All arrays are formed once using pretreatment information in the context."""

    basis: np.ndarray
    v: np.ndarray
    leverage: np.ndarray

    @classmethod
    def fit(cls, base, added):
        if len(base) != len(added):
            raise ValueError("different context sizes")
        b = span(base)
        v = residual(columns(added), b)
        keep = np.mean(v**2, axis=0) > 1.0e-5
        return cls(b, v[:, keep], np.sum(b**2, axis=1))

    def weight(self, study):
        if study.n != len(self.basis):
            raise ValueError("wrong study length")
        if self.v.shape[1] == 0 or study.n - self.basis.shape[1] < 64:
            return 0.5
        y, valid = working_response(study)
        if not all(valid):
            raise ValueError("inadequate follow-up")
        r = residual(study.a, self.basis)
        norm = np.linalg.norm(r)
        if norm < 1.0e-7:
            return 0.5
        d = r / norm
        # Partial out treatment in both sides of the factual outcome regression.
        err = residual(y - y.mean(), self.basis)
        err -= d * (d @ err)
        if err.std() > 1.0e-7 * y.std():
            err /= err.std()
        else:
            err.fill(0.0)
        v = self.v - d[:, None] * (d @ self.v)
        h = self.leverage + d**2
        stats = np.stack(
            [
                scores(self.v, r, self.leverage),
                scores(v, err, h),
                scores(self.v, r * err, h),
            ]
        )
        return mixture(stats)


def blend(base, expanded, weight):
    if (
        base.shape != expanded.shape
        or base.ndim != 2
        or base.shape[1] != 2
        or not 0.0 <= weight <= 1.0
        or not np.isfinite(base).all()
        or not np.isfinite(expanded).all()
    ):
        raise ValueError("expected two aligned arm forecasts and a convex weight")
    return (1 - weight) * base + weight * expanded
