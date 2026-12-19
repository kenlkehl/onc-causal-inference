"""Derive directions from a separate response panel, up to full-rank recoding.

The reference rows anchor each trial's endpoint. Each study supplies one
realized outcome per person under independent equal-probability assignment.
No target-study responses and no clinical feature annotations are needed.
"""

import numpy as np

from oci.estimator_lab.orient import mixture_rotation, residualize, whitening
from oci.note_learning.correlated import dictionary
from oci.note_learning.directions import Projection, covariance


def canonical_seed(m, k, seed):
    """Anchor the initial rotation in task space.

    The procedure does not depend on the signs or axes chosen by the SVD,
    provided the leading subspace is separated at its boundary.
    """
    u, s, vt = np.linalg.svd(m, full_matrices=False)
    if k > len(s) or k < 1 or s[k - 1] < 1e-10:
        raise ValueError("insufficient association rank")
    if len(s) > k and s[k - 1] - s[k] <= 1e-10 * s[0]:
        raise ValueError("ambiguous boundary of the task subspace")
    probes = np.random.default_rng(seed).normal(size=(len(m), k))
    a, t, b = np.linalg.svd(u[:, :k].T @ probes, full_matrices=False)
    if t.min() < 1.0e-10:
        raise ValueError("degenerate task anchor")
    q = vt[:k].T @ (a @ b)
    return (q @ mixture_rotation(m @ q)).T


def basis(
    center, w, associations, n, *, count=64, penalty=0.23, steps=30, threshold=2.5, seed=6102026
):
    if (
        associations.ndim != 2
        or not np.isfinite(associations).all()
        or not np.isfinite(w).all()
        or w.shape != (len(center), associations.shape[1])
        or not n >= 4
        or not np.isfinite(threshold)
        or threshold <= 0
        or steps < 1
    ):
        raise ValueError("invalid training summaries")
    floor = threshold * np.sqrt(associations.shape[1] / n)
    m = associations / np.maximum(np.linalg.norm(associations, axis=1, keepdims=True), floor)
    init = canonical_seed(m, count, seed)
    d, b, h = dictionary(m, count, penalty=penalty, iterations=steps, initial=init)
    if not np.isfinite(h).all() or np.diff(h).max(initial=0.0) > 1.0e-7:
        raise ArithmeticError("unstable sparse factorization")
    strength = np.linalg.norm(b, axis=0)
    good = strength > 1.0e-5
    if not np.any(good):
        raise ValueError("no reproducible directions at this penalty")
    order = int(good.sum())
    projection = Projection(center, w @ d[good].T, np.eye(order), strength[good])
    projection.validate()
    return projection, {
        "rank": w.shape[1],
        "directions": order,
        "loss": float(h[-1]),
        "nonzero": float(np.count_nonzero(b) / len(m)),
    }


def estimate(x, treatment, response, group, reference, **options):
    """Fit using other populations, whose treatment assignments are fair coins.

    The column order of the response panel is fixed before fitting. A treatment
    difference on a new task remains to be learned from its factual context.
    """
    if (
        x.ndim != 2
        or not np.isfinite(x).all()
        or not x.shape[1]
        or treatment.ndim != 2
        or response.shape != treatment.shape
        or reference.dtype != bool
        or group.shape != (len(x),)
        or reference.shape != (len(x),)
        or len(treatment) != len(x)
        or (~reference).sum() < 4
        or reference.sum() < 2
    ):
        raise ValueError("unaligned auxiliary people")
    r = residualize(x[~reference], group[~reference])
    w = whitening(r)
    factors = np.zeros((len(x), w.shape[1]))
    factors[~reference] = r @ w
    cross = covariance(factors, treatment, response, group, reference)
    return basis(x[~reference].mean(0, dtype=float), w, cross, len(r), **options)
