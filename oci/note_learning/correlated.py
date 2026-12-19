"""Estimate shared, potentially correlated traits using independent response trials.

A task's association profile is expressed as a sparse sum of directions in
patient space. These directions may be correlated even when the coordinates
used for numerical conditioning are white.
"""

import numpy as np

from oci.estimator_lab.orient import mixture_rotation

from .directions import Projection


def codes(m, d, penalty, prior, steps):
    """Proximal gradient for one code per task with a shared unit dictionary."""
    # Each row of d is a unit vector in whitened patient space.
    g = d @ d.T
    scale = np.linalg.eigvalsh(g)[-1] * 1.00001
    target = (m @ d.T) / scale
    step = np.eye(len(d)) - g / scale
    z = prior
    for _ in range(steps):
        v = z @ step + target
        z = np.sign(v) * np.maximum(np.abs(v) - penalty / scale, 0.0)
    return z


def update(m, b, d):
    """Exact coordinate minimization subject to unit norm of each trait."""
    v = b.T @ m
    c = b.T @ b
    # Remove the coefficient of the entry being fitted.
    np.fill_diagonal(c, 0.0)
    for i in range(len(d)):
        atom = v[i] - c[i] @ d
        s = np.linalg.norm(atom)
        if s > 1.0e-9:
            d[i] = atom / s
    return d


def dictionary(matrix, count, *, penalty=0.19, iterations=30, initial=None, steps=8):
    """Fit sparse loadings with an orthogonal initial basis or warm start."""
    if (
        matrix.ndim != 2
        or min(matrix.shape) < count
        or count < 1
        or not np.isfinite(matrix).all()
        or not 0 < penalty < 1
        or min(steps, iterations) < 1
    ):
        raise ValueError("need finite associations, an admissible rank and positive penalty")
    if initial is None:
        u, s, vt = np.linalg.svd(matrix, full_matrices=False)
        if s[count - 1] <= 1.0e-10:
            raise ValueError("insufficient association rank")
        init = mixture_rotation(u[:, :count] * s[:count])
        d = init.T @ vt[:count]
    else:
        d = np.array(initial, dtype=float, copy=True)
    norms = np.linalg.norm(d, axis=1)
    if d.shape != (count, matrix.shape[1]) or not np.allclose(norms, 1.0):
        raise ValueError("initial directions must have unit norm")
    b = np.zeros((len(matrix), count))
    history = []
    for _ in range(iterations):
        b = codes(matrix, d, penalty, b, steps)
        d = update(matrix, b, d)
        loss = np.sum((matrix - b @ d) ** 2) / 2 + penalty * np.abs(b).sum()
        history.append(loss)
    return d, b, np.array(history)


def fit(
    center, transform, associations, n, *, count=64, penalty=0.19, iterations=30, threshold=2.5
):
    """Weight informative association profiles more evenly across endpoints.

    Under the standardized independent null, the typical norm is sqrt(p/n).
    We bound the scaling factor for noisy profiles at this scale.
    """
    if (
        n < 2
        or not np.isfinite(threshold)
        or threshold <= 0
        or transform.shape != (len(center), associations.shape[1])
    ):
        raise ValueError("invalid task inputs")
    floor = threshold * np.sqrt(associations.shape[1] / n)
    x = associations / np.maximum(np.linalg.norm(associations, axis=1, keepdims=True), floor)
    d, b, h = dictionary(x, count, penalty=penalty, iterations=iterations)
    if not np.isfinite(h).all() or np.diff(h).max(initial=0) > 1.0e-7:
        raise ValueError("dictionary optimization failed")
    strength = np.linalg.norm(b, axis=0)
    use = strength > 1.0e-6
    if not use.any():
        raise ValueError("no active directions")
    # Save as an unrotated projection. The basis itself is unconstrained.
    proj = Projection(center, transform @ d[use].T, np.eye(use.sum()), strength[use])
    proj.validate()
    return proj, {
        "start": h[0],
        "end": h[-1],
        "directions": int(use.sum()),
        "active_per_task": np.mean((b != 0).sum(1)),
        "max_correlation": np.abs(d @ d.T - np.eye(count)).max(),
    }
