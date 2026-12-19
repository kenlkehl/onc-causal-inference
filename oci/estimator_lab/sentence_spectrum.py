"""Unsupervised patient measurements from a variable set of sentence vectors.

No recurrent string, disease dictionary, feature names or patient labels
are required. Fit on unlabelled context records. Each unique sentence can
be embedded once, even if it occurs many times, by using a sparse matrix
of patient by sentence counts. Query language cannot influence the fit.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .orient import rotate


def check(x, z):
    x = sparse.csr_matrix(x, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    if (
        len(z.shape) != 2
        or not z.shape[1]
        or not np.isfinite(z).all()
        or x.shape[1] != len(z)
        or not np.isfinite(x.data).all()
        or np.any(x.data < 0.0)
        or not (x.data == np.floor(x.data)).all()
    ):
        raise ValueError("expected a count matrix and aligned sentence vectors")
    return x, z


def whitening(y, p, regularization):
    """Shrinkage whitening of the per-mention contribution to covariance."""
    weighted = np.sqrt(p)[:, None] * y
    if weighted.shape[0] < weighted.shape[1]:
        val, u = np.linalg.eigh(weighted @ weighted.T)
        keep = val > max(1.0e-10, val[-1] * 1.0e-7)
        data = val[keep]
        basis = weighted.T @ u[:, keep] / np.sqrt(data)
    else:
        val, u = np.linalg.eigh(weighted.T @ weighted)
        keep = val > max(1.0e-10, val[-1] * 1.0e-7)
        data = val[keep]
        basis = u[:, keep]
    if not len(data):
        return np.empty((y.shape[1], 0)), np.empty(0)
    a = regularization * data.mean()
    return basis / np.sqrt(data + a), data / (data + a)


def gram(x, values, baseline):
    rows = x @ values
    rows -= rows.mean(0)
    c = rows.T @ rows / len(rows)
    c[np.diag_indices(len(c))] -= baseline
    return c


def scramble(x, seed):
    """Preserve sentence and patient totals. Allow repeats under this null."""
    rng = np.random.default_rng(seed)
    counts = np.asarray(x.data, dtype=np.int64)
    indices = rng.permutation(np.repeat(x.indices, counts))
    edges = np.r_[0, np.cumsum(np.asarray(x.sum(1), dtype=np.int64).ravel())]
    return sparse.csr_matrix((np.ones(len(indices)), indices, edges), shape=x.shape)


@dataclass(frozen=True)
class Spectrum:
    center: np.ndarray
    directions: np.ndarray
    means: np.ndarray
    scales: np.ndarray
    selected: np.ndarray
    control: float

    @classmethod
    def fit(cls, x, z, *, regularization=0.5, limit=32, seed=6311, margin=1.06, metric="fourth"):
        x, z = check(x, z)
        n = x.shape[0]
        if (
            n < 16
            or not 1 <= limit <= 128
            or not 0 <= regularization <= 100
            or not 0.5 <= margin <= 10
        ):
            raise ValueError("invalid sample or settings")
        p = np.asarray(x.mean(0)).ravel()
        # Unseen columns must never determine centering, rotation or the
        # individual contribution to the noise floor.
        use = p > 0
        if use.sum() < 2:
            raise ValueError("too few distinct sentences")
        x = x[:, use]
        z = z[use]
        p = p[use]
        center = (p @ z) / p.sum()
        y = z - center
        axes, baseline = whitening(y, p, regularization)
        if not len(baseline):
            raise ValueError("constant sentence vectors")
        w = y @ axes
        noise = gram(scramble(x, seed), w, baseline)
        ref = max(1.0e-8, float(np.linalg.eigvalsh(noise)[-1]))
        val, v = np.linalg.eigh(gram(x, w, baseline))
        k = min(limit, int((val > margin * ref).sum()))
        directions = axes @ v[:, ::-1][:, :k]
        if k and metric is not None:
            load = y @ directions
            # Sample according to occurrence to avoid rotating towards
            # extremely rare variations of a common statement.
            idx = np.random.default_rng(seed + 1).choice(
                len(p), size=min(int(x.sum()), 4096), p=p / p.sum()
            )
            load = load[idx]
            load = load / np.maximum(1.0e-8, np.linalg.norm(load, axis=0))
            directions = directions @ rotate(load, metric=metric)
        features = x @ (y @ directions)
        return cls(
            center,
            directions,
            features.mean(0),
            np.maximum(1.0e-8, features.std(0)),
            val[::-1][:k],
            ref,
        )

    def project(self, x, z):
        x, z = check(x, z)
        if z.shape[1] != len(self.center):
            raise ValueError("different sentence space")
        return (x @ ((z - self.center) @ self.directions) - self.means) / self.scales
