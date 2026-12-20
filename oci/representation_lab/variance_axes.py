"""Learn coordinates from changes in covariance across unlabeled populations.

A common linear transformation is fitted using only patient vectors and
the grouping into historical populations. The fitting criterion uses
products of moments in disjoint samples. Clinical factors need not
actually be recoverable from these changes.
"""

from dataclasses import dataclass

import numpy as np


def matchings(d):
    """A sweep of disjoint, simultaneous plane rotations covering every pair."""
    if d < 2:
        raise ValueError("need multiple columns")
    order = np.arange(d + (d % 2))
    k = len(order) // 2
    for _ in range(len(order) - 1):
        a, b = order[:k], order[k:][::-1]
        use = (a < d) & (b < d)
        yield a[use].copy(), b[use].copy()
        order[1:] = np.roll(order[1:], 1)


def objective(h):
    left, right = np.diagonal(h, axis1=-2, axis2=-1)
    return float(np.sum(left * right) / len(left))


def turn_in_place(x, i, j, c, s):
    """Apply the same right rotation to the last dimension of each matrix."""
    a, b = x[..., i], x[..., j]
    x[..., i] = a * c + b * s
    x[..., j] = b * c - a * s


def diagonalize(matrices, *, steps=14, tol=1.0e-5):
    """Maximize a split-sample diagonal score via exact Jacobi updates."""
    x = np.array(matrices, dtype=np.float64, copy=True)
    if (
        x.ndim != 4
        or len(x) != 2
        or x.shape[1] < 2
        or x.shape[-2] != x.shape[-1]
        or steps < 1
        or not np.isfinite(x).all()
        or not np.allclose(x, x.swapaxes(-1, -2), atol=1.0e-10)
    ):
        raise ValueError("need two samples of corresponding symmetric matrices")
    d = x.shape[-1]
    r = np.eye(d)
    trace = [objective(x)]
    indices = tuple(matchings(d))
    for _ in range(steps):
        for i, j in indices:
            u, v = 0.5 * (x[:, :, i, i] - x[:, :, j, j])
            a, b = x[:, :, i, j]
            numer = (u * b + v * a).sum(0)
            denom = (u * v - a * b).sum(0)
            angle = 0.25 * np.arctan2(numer, denom)
            c, s = np.cos(angle), np.sin(angle)
            turn_in_place(x, i, j, c, s)
            turn_in_place(x.swapaxes(-1, -2), i, j, c, s)
            turn_in_place(r, i, j, c, s)
        trace.append(objective(x))
        eps = 1.0e-9 * max(1.0, abs(trace[-2]))
        if trace[-1] < trace[-2] - eps:
            raise ArithmeticError("inconsistent rotation")
        if trace[-1] - trace[-2] <= tol * max(1.0e-10, abs(trace[-1])):
            break
    if not np.allclose(r.T @ r, np.eye(d), atol=1.0e-8):
        raise ArithmeticError("lost orthogonality")
    return r, trace


def moments(x, groups, seed):
    if (
        x.ndim != 2
        or x.shape[1] < 2
        or not np.isfinite(x).all()
        or groups.shape != (len(x),)
        or len(np.unique(groups)) < 2
    ):
        raise ValueError("need complete historical samples from multiple populations")
    rng = np.random.default_rng(seed)
    halves = []
    for v in np.unique(groups):
        idx = np.flatnonzero(groups == v)
        if len(idx) < 10:
            raise ValueError("insufficient patients per historical population")
        halves.append(
            [
                np.cov(x[t], rowvar=False)
                for t in np.array_split(rng.permutation(idx), 2)
            ]
        )
    return np.stack(halves, axis=1)


def project(h, w):
    z = h - h.mean(1, keepdims=True)
    return (w.T @ z) @ w


def scale(x, groups):
    """Unweighted average of within-population covariances."""
    return np.mean(
        [np.cov(x[groups == g], rowvar=False) for g in np.unique(groups)], axis=0
    )


@dataclass(frozen=True)
class Axes:
    center: np.ndarray
    initial: np.ndarray
    basis: np.ndarray

    def transform(self, x):
        if x.ndim != 2 or len(self.center) != x.shape[1] or not np.isfinite(x).all():
            raise ValueError("incompatible vectors")
        return (x - self.center) @ self.basis

    def check(self, x, groups):
        cov = moments(x, groups, 415236)
        return {
            "before": objective(project(cov, self.initial)),
            "after": objective(project(cov, self.basis)),
            "total": float(
                np.mean(np.linalg.norm(project(cov, self.initial), axis=(-1, -2)) ** 2)
            ),
        }


def fit(x, groups, *, width=None, ridge=0.0, seed=12861, steps=14, shuffled=False):
    """Fit using the history alone. Width defaults to the number of features.

    Very low variance components are removed. Within that rank, if a
    reduction is needed, keep the strongest population changes. Shuffling
    destroys group identities for the final diagonalization only.
    """
    x = np.asarray(x, dtype=np.float64)
    groups = np.asarray(groups)
    orig = moments(x, groups, seed)
    if not 0.0 <= ridge <= 1.0:
        raise ValueError("invalid partial whitening")
    d = x.shape[1]
    width = d if width is None else width
    if not 2 <= width <= d:
        raise ValueError("invalid width")
    cov = scale(x, groups)
    w, vec = np.linalg.eigh(cov)
    keep = w > w[-1] * 1.0e-7
    if keep.sum() < width:
        raise ValueError("rank deficient across groups")
    root = vec[:, keep][:, ::-1] / np.sqrt(
        (1.0 - ridge) * w[keep][::-1] + ridge * w[keep].mean()
    )
    mat = project(orig, root)
    if width < root.shape[1]:
        # Under the diagonal population model, the eigenvalues below
        # correspond to mean squared shifts in relative variances.
        go = np.mean(mat[0] @ mat[1], axis=0)
        _, select = np.linalg.eigh(0.5 * (go + go.T))
        root = root @ select[:, ::-1][:, :width]
    if shuffled:
        orig = moments(x, np.random.default_rng(seed + 1).permutation(groups), seed)
    transform, trace = diagonalize(project(orig, root), steps=steps)
    # Orient signs using only the fitted map. Predictions in a new site
    # do not depend on the order, number, or outcomes of its patients.
    r = root @ transform
    r = r * np.sign(r[np.argmax(abs(r), axis=0), np.arange(width)])
    return Axes(x.mean(0), root, r), trace
