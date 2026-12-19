"""Use paired histories to find useful directions in a distributed representation.

A rotation of all embedding coordinates gives the same measurements up to
roundoff, ties, and rotations within repeated eigenvalues. The basis can be
nonorthogonal. Nothing here requires assignments, study outcomes, patient
roles, knowledge of the simulator or parsing feature names.
"""

from dataclasses import dataclass

import numpy as np


def center(x, site, training):
    """Remove historical population means estimated on training patients."""
    if x.ndim != 2 or site.shape != (len(x),) or not np.isfinite(x).all():
        raise ValueError("expected a complete matrix of historical observations")
    out = np.empty_like(x, dtype=float)
    for key in np.unique(site):
        g = site == key
        here = g & training
        if here.sum() < 2:
            raise ValueError("missing training patients from population")
        out[g] = x[g] - x[here].mean(0, dtype=float)
    return out


def pivots(gram, quality, count, cutoff):
    """Greedy conditional variance weighted by held-patient recoverability.

    Operate in embedding space, avoiding a large matrix indexed by all pairs
    of historical measurements. gram is a factor with one row per input cue.
    """
    if (
        gram.ndim != 2
        or quality.shape != (len(gram),)
        or count < 1
        or not (0 < cutoff < 1)
        or not np.isfinite(gram).all()
        or np.min(quality) < 0
        or not np.isfinite(quality).all()
    ):
        raise ValueError("invalid cue geometry")
    norm = np.linalg.norm(gram, axis=1)
    residual = gram / np.maximum(norm, 1e-12)[:, None]
    valid = norm > 1e-10
    keep, strength = [], []
    for _ in range(min(count, gram.shape[1])):
        value = np.einsum("ij,ij->i", residual, residual) * quality * valid
        j = int(value.argmax())
        if value[j] < cutoff:
            break
        keep.append(j)
        strength.append(float(value[j]))
        vector = residual[j] / np.linalg.norm(residual[j])
        residual -= np.outer(residual @ vector, vector)
        valid[j] = False
    return np.array(keep, dtype=int), np.array(strength, dtype=float)


def complete(cov, cue, width):
    """Keep the measured coordinates and add the leading unexplained components."""
    d = len(cov)
    if cov.shape != (d, d) or cue.shape[0] != d or not 0 <= cue.shape[1] <= width <= d:
        raise ValueError("inconsistent measurement count")
    norm = np.sqrt(np.maximum(0, (cue * (cov @ cue)).sum(0)))
    if np.any(norm < 1e-9):
        raise ValueError("no variation in selected direction")
    axes = cue / norm
    k = width - axes.shape[1]
    size = np.linalg.eigvalsh(cov)[-1]
    if k == 0:
        return axes
    unexplained = np.eye(d)
    if axes.shape[1]:
        s = axes.T @ cov
        unexplained -= axes @ np.linalg.solve(s @ axes, s)
    residual = unexplained.T @ cov @ unexplained
    value, vec = np.linalg.eigh((residual + residual.T) * 0.5)
    v = value[::-1][:k]
    if np.any(v <= max(1e-9 * size, 1e-14)):
        raise ValueError("insufficient remaining rank")
    residual_axes = unexplained @ vec[:, ::-1][:, :k]
    return np.column_stack([axes, residual_axes / np.sqrt(v)])


@dataclass(frozen=True)
class Map:
    location: np.ndarray
    coefficients: np.ndarray
    cue: np.ndarray
    score: np.ndarray
    residual: np.ndarray

    def transform(self, x):
        if x.ndim != 2 or x.shape[1] != len(self.location) or not np.isfinite(x).all():
            raise ValueError("incompatible patient vectors")
        return (x - self.location) @ self.coefficients


def fit(
    x, targets, site, training, valid, *, width=80, ridge=0.015, cutoff=0.015, batch=96
):
    """Fit directions and select distinct, generalizing signals in a historical set."""
    if (
        x.ndim != 2
        or targets.ndim != 2
        or site.shape != (len(x),)
        or len(targets) != len(x)
        or not targets.shape[1]
        or not 0 < width <= x.shape[1]
        or batch < 1
        or ridge <= 0
        or not np.isfinite(ridge)
        or not np.isfinite(site).all()
        or not np.isfinite(x).all()
        or not np.isfinite(targets).all()
    ):
        raise ValueError("invalid patient panel")
    if any(
        idx.ndim != 1
        or len(idx) < 3
        or idx.dtype.kind not in "iu"
        or idx.min() < 0
        or idx.max() >= len(x)
        for idx in (training, valid)
    ):
        raise ValueError("invalid membership")
    ids = np.r_[training, valid]
    if len(np.unique(ids)) != len(ids):
        raise ValueError("overlapping historical patients")
    members = np.zeros(len(ids), bool)
    members[: len(training)] = True
    h = center(x[ids], site[ids], members)
    tr, va = h[members], h[~members]
    cov = (tr.T @ tr) / len(tr)
    scale = cov.trace() / len(cov)
    if scale < 1e-14:
        raise ValueError("constant inputs")
    inverse = np.linalg.inv(cov + np.eye(len(cov)) * scale * ridge) / len(tr)
    weights, scores = [], []
    for start in range(0, targets.shape[1], batch):
        y = center(targets[ids, start : start + batch], site[ids], members)
        c = inverse @ (tr.T @ y[members])
        truth = y[~members]
        prediction = va @ c
        # Validate within-site variation, not between-site mean differences.
        keep = np.ones(len(va), dtype=bool)
        truth = center(truth, site[valid], keep)
        prediction = center(prediction, site[valid], keep)
        error = ((prediction - truth) ** 2).sum(0)
        baseline = (truth * truth).sum(0)
        r2 = np.where(baseline > 1e-9, 1 - error / np.maximum(baseline, 1e-9), 0.0)
        weights.append(c)
        scores.append(np.maximum(0.0, r2))
    coef = np.column_stack(weights)
    quality = np.concatenate(scores)
    eigen, v = np.linalg.eigh(cov)
    factor = coef.T @ (v * np.sqrt(np.maximum(eigen, 0.0)))
    keys, strength = pivots(factor, quality, width, cutoff)
    matrix = complete(cov, coef[:, keys], width)
    if not np.isfinite(matrix).all():
        raise ArithmeticError("nonfinite map")
    return Map(x[training].mean(0, dtype=float), matrix, keys, quality[keys], strength)
