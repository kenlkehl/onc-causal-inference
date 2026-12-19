"""Discover sparse source directions from many distinct observation tasks.

The identifying assumption here concerns how differently the same latent
sources influence many tasks. Patient traits themselves may be Gaussian.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def residualize(x, group):
    out = x.astype(np.float64, copy=True)
    for g in np.unique(group):
        use = group == g
        out[use] -= out[use].mean(0)
    if not np.isfinite(out).all():
        raise ValueError("nonfinite encoder scores")
    return out


def whitening(x):
    gram = x.T @ x / len(x)
    value, vectors = np.linalg.eigh(gram)
    ok = value > max(1.0e-12, 1.0e-6 * value.max())
    if not ok.any():
        raise ValueError("no variable features")
    return vectors[:, ok] / np.sqrt(value[ok])


def rotate(loadings, iterations=125, seed=539382, metric="fourth"):
    """Maximize sparsity after whitening across tasks, keeping arbitrary signs."""
    m, d = loadings.shape
    if metric not in ("fourth", "logcosh"):
        raise ValueError("unknown contrast")
    q = np.linalg.qr(np.random.default_rng(seed).normal(size=(d, d)))[0]
    for _ in range(iterations):
        z = loadings @ q
        if metric == "fourth":
            # Orthogonal varimax. Unit column energies make the variance
            # subtraction term constant under this rotation.
            g = z**3
            update = loadings.T @ g
        else:
            g = np.tanh(z)
            update = loadings.T @ g / m - q * (1.0 - (g * g).mean(0))
        u, _, vt = np.linalg.svd(update, full_matrices=False)
        new = u @ vt
        err = 1.0 - np.abs((new * q).sum(0)).min()
        q = new
        if err < 1.0e-8:
            break
    return q


def mixture_rotation(loadings):
    """Fit orthogonal axes under a sparse normal mixture of task effects.

    Model the bulk of coefficients as noisy estimates near zero. Alternate
    updating two empirical variances and a mixing weight with an orthogonal
    polar step. This step increases the log likelihood for fixed mixture
    parameters because the total squared coefficient norm is invariant.
    """
    from scipy.special import expit

    x = loadings / np.sqrt(np.maximum(np.mean(loadings**2), 1.0e-12))
    d = x.shape[1]
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    scaled = x / np.maximum(norms, 0.4 * np.sqrt(d))
    q = rotate(scaled)
    z = x @ q
    pi = 0.12
    v0 = min(0.8, max(1.0e-5, (np.median(abs(z)) / 0.67449) ** 2))
    v1 = max(1.1, (1 - (1.0 - pi) * v0) / pi)
    for _ in range(75):
        g = 0.5 * (1.0 / v0 - 1.0 / v1)
        w = expit(np.log(pi / (1.0 - pi)) + 0.5 * np.log(v0 / v1) + g * z * z)
        small = 1.0 - w
        v0 = max(1.0e-6, ((small * z * z).sum() + 0.02) / (small.sum() + 0.02))
        v1 = max(v0 * 1.01, ((w * z * z).sum() + 0.02) / (w.sum() + 0.02))
        pi = np.clip(w.mean(), 0.001, 0.8)
        u, _, vt = np.linalg.svd(x.T @ (w * z), full_matrices=False)
        new = u @ vt
        change = 1.0 - np.abs((new * q).sum(0)).min()
        q = new
        z = x @ q
        if change < 1.0e-10:
            break
    return q


def signature(cross, *, k=None, metric="fourth"):
    """Recover directions from the task-by-embedding cross-covariance."""
    u, s, vt = np.linalg.svd(cross, full_matrices=False)
    k = min(int((s > max(1.0e-8, s.max() * 1.0e-5)).sum()), k or len(s))
    if k < 1:
        raise ValueError("no shared variation")
    u = u[:, :k]
    # Row scaling prevents the most frequent / highest-variance tasks
    # from determining the entire basis.
    normalized = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), np.sqrt(k / len(u)) * 0.5)
    if metric in ("mixture", "unscaled"):
        observations = u * s[:k]
        if metric == "mixture":
            q = mixture_rotation(observations)
        else:
            q = rotate(
                observations
                / np.maximum(np.linalg.norm(observations, axis=1, keepdims=True), 1.0e-8)
            )
        axes = vt[:k].T @ q
    elif metric == "polar":
        q = rotate(normalized / np.sqrt(np.mean(normalized**2)), metric="fourth")
        axes = vt[:k].T @ q
    else:
        if metric == "fourth":
            q = rotate(normalized / np.sqrt(np.mean(normalized**2)), metric=metric)
        else:
            q = rotate(u * np.sqrt(len(u)), metric=metric)
        axes = (vt[:k].T * s[:k]) @ q
    return axes / np.maximum(np.linalg.norm(axes, axis=0), 1.0e-8)


@dataclass
class Orientation:
    center: np.ndarray
    matrix: np.ndarray

    def apply(self, x):
        return (np.asarray(x) - self.center) @ self.matrix

    def save(self, path):
        np.savez_compressed(path, center=self.center, matrix=self.matrix)

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as data:
            return cls(data["center"], data["matrix"])

    @classmethod
    def learn(cls, x, tasks, groups, **options):
        if len(x) != len(tasks) or len(x) != len(groups):
            raise ValueError("unaligned auxiliary tasks")
        z = residualize(x, groups)
        w = whitening(z)
        task = residualize(tasks, groups)
        task /= np.maximum(task.std(0), 1.0e-7)
        cross = task.T @ (z @ w) / len(z)
        mat = w @ signature(cross, **options)
        return cls(np.mean(x, 0, dtype=np.float64), mat)
