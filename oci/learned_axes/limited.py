"""Transfer a coordinate system with few auxiliary labels, or with paired views.

All fit functions take historical patients only. The masked panel contains
observations only at indicated positions. NaN marks every missing observation.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from oci.estimator_lab.orient import residualize, whitening

from .task_orientation import basis


@dataclass(frozen=True)
class History:
    center: np.ndarray
    scale: np.ndarray
    z: np.ndarray
    group: np.ndarray

    @classmethod
    def prepare(cls, x, group):
        group = np.asarray(group)
        if (
            x.ndim != 2
            or len(x) < 4
            or x.shape[1] == 0
            or not np.isfinite(x).all()
            or group.shape != (len(x),)
            or group.dtype.kind not in "iu"
            or np.min(np.unique(group, return_counts=True)[1]) < 2
        ):
            raise ValueError("need finite recordings and at least two people per cohort")
        r = residualize(x, group)
        w = whitening(r)
        return cls(x.mean(0, dtype=float), w, r @ w, group)

    def from_anchors(self, extra, *, keep=3072, **options):
        """Learn oriented coordinates from a different view of the same people."""
        m, score = associations(self.z, extra, self.group)
        if keep < 1:
            raise ValueError("nonpositive anchor count")
        active = np.flatnonzero(score > 0)
        use = active[np.argsort(-score[active], kind="stable")[:keep]]
        if len(use) < options.get("count", 64):
            raise ValueError("too few informative anchors")
        out, fit = basis(self.center, self.scale, m[use], len(self.z), **options)
        fit.update(anchors=len(use), weakest=float(score[use[-1]]), strongest=float(score[use[0]]))
        return out, fit

    def from_observations(self, a, y, reference_a, reference_y, **options):
        """Across studies with a common observation budget, standardize by task.

        Each reference panel supplies a location from independent people.
        Missing entries in either panel must be absent from both A and Y.
        """
        valid = check(a, y)
        ref = check(reference_a, reference_y)
        if len(a) != len(self.z) or a.shape[1] != ref.shape[1] or ref.sum(0).min() < 2:
            raise ValueError("misaligned historical tasks")
        means = np.nansum(reference_y, axis=0, dtype=np.float64) / ref.sum(0)
        m = []
        n = []
        for j in range(y.shape[1]):
            chosen = valid[:, j]
            group = self.group[chosen]
            dof = len(group) - len(np.unique(group))
            if dof < 4:
                raise ValueError("too few separate observations for a historical question")
            delta = y[chosen, j] - means[j]
            sign = 2.0 * a[chosen, j] - 1.0
            target = residualize(np.column_stack([delta, delta * sign]), group)
            target /= np.maximum(np.sqrt(np.mean(target**2, axis=0)), 1e-7)
            m.extend(target.T @ self.z[chosen] / len(group))
            n.append(len(group))
        # Use the smallest observed sample size to scale the dictionary penalty.
        out, fit = basis(self.center, self.scale, np.asarray(m), min(n), **options)
        fit.update(minimum=int(min(n)), maximum=int(max(n)), responses=int(valid.sum()))
        return out, fit


def check(a, y):
    if (
        a.ndim != 2
        or min(a.shape) < 1
        or a.shape != y.shape
        or not np.array_equal(np.isnan(a), np.isnan(y))
        or not np.isin(a[np.isfinite(a)], [0, 1]).all()
        or np.isinf(y).any()
        or np.isinf(a).any()
    ):
        raise ValueError("paired assignments and responses expected for every observation")
    return ~np.isnan(y)


def associations(z, extra, group):
    """Within-cohort correlations and excess squared norms above permutation.

    Assumes z is centered within cohort. Does not materialize a dense
    patients-by-vocabulary array. Uses a separate null for each anchor.
    """
    x = sparse.csr_matrix(extra, dtype=np.float64, copy=True)
    x.sum_duplicates()
    if (
        x.shape[0] != len(z)
        or x.shape[1] < 1
        or group.shape != (len(z),)
        or not np.isfinite(x.data).all()
        or not np.isfinite(z).all()
    ):
        raise ValueError("need a finite aligned view of the historical people")
    x.sort_indices()
    vari = np.zeros(x.shape[1])
    noise = np.zeros(x.shape[1])
    for g in np.unique(group):
        ix = group == g
        sub = x[ix]
        size = sub.shape[0]
        if size < 2 or np.abs(z[ix].mean(0)).max() > 1e-7:
            raise ValueError("need centered historical embeddings and nonsingleton groups")
        mu = np.asarray(sub.sum(0)).ravel()
        sq = np.bincount(sub.indices, weights=sub.data**2, minlength=x.shape[1])
        scatter = np.maximum(0.0, sq - mu**2 / size)
        vari += scatter
        noise += scatter * np.sum(z[ix] ** 2) / (size - 1)
    m = x.T @ z
    denom = np.maximum(len(z) * vari, 1e-12)
    m /= np.sqrt(denom)[:, None]
    m[vari < 1.0e-10] = 0.0
    score = np.einsum("ij,ij->i", m, m) - noise / denom
    return m, score
