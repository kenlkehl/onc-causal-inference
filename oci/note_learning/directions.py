"""Orient an existing chart representation using independent randomized responses.

This operates after language training on a disjoint set of trial mechanisms
applied to the same auxiliary patients. Development studies are absent.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from oci.estimator_lab.orient import mixture_rotation, residualize, rotate, whitening


@dataclass
class Projection:
    center: np.ndarray
    basis: np.ndarray
    rotation: np.ndarray
    singular: np.ndarray

    def validate(self):
        d, k = self.basis.shape
        if (
            self.center.shape != (d,)
            or self.rotation.shape != (k, k)
            or self.singular.shape != (k,)
            or k < 1
            or (self.singular <= 0).any()
            or not all(
                np.isfinite(x).all()
                for x in (self.center, self.rotation, self.basis, self.singular)
            )
            or not np.allclose(self.rotation.T @ self.rotation, np.eye(k), atol=1.0e-6)
        ):
            raise ValueError("invalid trial projection")

    def transform(self, x, *, rotate=True):
        self.validate()
        if x.ndim != 2 or x.shape[1] != len(self.center) or not np.isfinite(x).all():
            raise ValueError("need complete patient vectors")
        z = (x - self.center) @ self.basis
        return z @ self.rotation if rotate else z

    def save(self, path, reader):
        self.validate()
        with Path(path).open("xb") as f:
            np.savez(
                f,
                center=self.center,
                basis=self.basis,
                rotation=self.rotation,
                singular=self.singular,
                reader=reader,
            )

    @classmethod
    def load(cls, path, reader):
        with np.load(path, allow_pickle=False) as f:
            if str(f["reader"]) != reader:
                raise ValueError("wrong sequence reader")
            value = cls(f["center"], f["basis"], f["rotation"], f["singular"])
        value.validate()
        return value


def covariance(z, a, y, site, ref, *, block=64):
    """Rows are empirical trial associations. Center both sides within sites."""
    if (
        z.ndim != 2
        or y.ndim != 2
        or len(z) != len(y)
        or a.shape != y.shape
        or not np.isin(a, [0, 1]).all()
        or site.shape != (len(y),)
        or not np.isfinite(z).all()
        or not np.isfinite(y).all()
        or ref.dtype != np.bool_
        or ref.shape != (len(y),)
        or ref.sum() < 2
        or (~ref).sum() < 3
        or block < 1
    ):
        raise ValueError("invalid randomized response panel")
    obs = ~ref
    out = []
    for j in range(0, y.shape[1], block):
        s = slice(j, j + block)
        val = y[obs, s].astype(np.float64) - y[ref, s].mean(0, dtype=np.float64)
        # With fair treatment the rows target half the contrast and midpoint.
        sign = 2.0 * a[obs, s].astype(np.float64) - 1.0
        for target in (val, val * sign):
            targets = residualize(target, site[obs])
            targets /= np.maximum(np.sqrt(np.mean(targets * targets, 0)), 1.0e-7)
            out.append(targets.T @ z[obs] / obs.sum())
    return np.vstack(out)


def fit(x, a, y, site, ref, *, rank=48, method="mixture"):
    """Whiten within-site covariance and seek sparse loadings across trials."""
    if (
        x.ndim != 2
        or not np.isfinite(x).all()
        or len(x) <= x.shape[1]
        or site.shape != (len(x),)
        or ref.shape != (len(x),)
        or ref.dtype != np.bool_
        or (~ref).sum() <= x.shape[1]
        or not 1 <= rank <= x.shape[1]
        or method not in {"mixture", "fourth"}
    ):
        raise ValueError("invalid projection design")
    enc = residualize(x[~ref], site[~ref])
    w = whitening(enc)
    vectors = np.zeros((len(x), w.shape[1]))
    vectors[~ref] = enc @ w
    assoc = covariance(vectors, a, y, site, ref)
    u, s, vt = np.linalg.svd(assoc, full_matrices=False)
    k = min(rank, int((s > max(s.max() * 1.0e-7, 1.0e-8)).sum()))
    if not k:
        raise ValueError("no response variation")
    loadings = u[:, :k] * s[:k]
    if method == "mixture":
        q = mixture_rotation(loadings)
    else:
        q = rotate(loadings, metric="fourth")
    projection = Projection(x[~ref].mean(0, dtype=np.float64), w @ vt[:k].T, q, s[:k])
    projection.validate()
    return projection
