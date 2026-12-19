"""Compare frozen arm predictions against a separate randomized sample.

One observed outcome per test patient suffices to estimate differences in
mean squared prediction error. The trial must use known, interior assignment
probabilities. Each endpoint must be observed for the assigned treatment.
An RMST audit requires restricted follow-up through the requested horizon.
"""

from dataclasses import dataclass

import numpy as np

NAMES = (
    "control",
    "treated",
    "cate",
    "average",
    "within",
    "control_grouped",
    "treated_grouped",
    "effect_grouped",
)


def groups(reference, count):
    if reference.ndim != 1 or not isinstance(count, int) or count < 1:
        raise ValueError("need a score and a positive group count")
    q = np.arange(1, count) / count
    return np.searchsorted(np.unique(np.quantile(reference, q)), reference)


def pool(x, indices):
    clean = np.unique(indices, return_inverse=True)[1].ravel()
    return (np.bincount(clean, weights=x) / np.bincount(clean))[clean]


def weights(model, reference, count, grouping):
    """Map mean differences to error improvements. Both fits share each partition."""
    n = len(model)
    control, treatment = (model - reference).T
    d = treatment - control
    mean = np.full(n, d.mean())
    v0 = np.array([1.0, 0.0])
    v1 = np.array([0.0, 1.0])
    delta = v1 - v0
    change = grouping[:, 1] - grouping[:, 0]
    columns = [
        (control, v0),
        (treatment, v1),
        (d, delta),
        (mean, delta),
        (d - mean, delta),
        (pool(control, groups(grouping[:, 0], count)), v0),
        (pool(treatment, groups(grouping[:, 1], count)), v1),
        (pool(d, groups(change, count)), delta),
    ]
    return np.stack(
        [2.0 * v[:, None] * direction[None] for v, direction in columns], axis=1
    )


@dataclass(frozen=True)
class Contrast:
    coefficient: np.ndarray
    known: np.ndarray
    anchor: np.ndarray
    probabilities: np.ndarray

    def evaluate(self, a, y):
        """One outcome per patient. Positive differences favor the candidate.

        The second quantity is a root sum of squared random corrections,
        divided by sample size. Its square is conservative in expectation
        under independent assignments and responses, conditional on patients.
        """
        n = len(self.known)
        a = np.asarray(a)
        y = np.asarray(y, dtype=np.float64)
        if (
            a.shape != (n,)
            or y.shape != (n,)
            or not np.isin(a, [0, 1]).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError(
                "expected an observed outcome and assignment for every patient"
            )
        idx = np.arange(n)
        arm = a.astype(int)
        residual = (y - self.anchor[idx, arm]) / self.probabilities[idx, arm]
        part = self.coefficient[idx, :, arm] * residual[:, None]
        estimate = np.mean(self.known + part, axis=0)
        uncertainty = np.linalg.norm(part, axis=0) / n
        return {
            k: (float(e), float(v))
            for k, e, v in zip(NAMES, estimate, uncertainty, strict=True)
        }


def fixed(candidate, reference, probability, *, anchor=None, grouping=None, count=10):
    """Freeze weights before assignments or outcomes are used.

    The optional grouping score defines common strata for comparing subgroup
    mean errors. It defaults to the reference estimates. A single, common
    anchor for the two fits may improve precision. Both must be fixed using
    information available before test sample outcomes or treatments.
    """
    u = np.asarray(candidate, dtype=np.float64)
    v = np.asarray(reference, dtype=np.float64)
    b = (u + v) / 2.0 if anchor is None else np.asarray(anchor, dtype=np.float64)
    g = v if grouping is None else np.asarray(grouping, dtype=np.float64)
    if (
        u.ndim != 2
        or not len(u)
        or u.shape[1] != 2
        or u.shape != v.shape
        or u.shape != b.shape
        or u.shape != g.shape
        or not all(np.isfinite(x).all() for x in (u, v, b, g))
    ):
        raise ValueError("expected paired patient by arm predictions")
    e = np.broadcast_to(np.asarray(probability, dtype=np.float64), (len(u),))
    if not np.all((0 < e) & (e < 1)):
        raise ValueError("randomization probabilities must be interior")
    odds = np.column_stack([1.0 - e, e])
    w = weights(u, v, count, g)
    known = (w * (b - (u + v) / 2.0)[:, None, :]).sum(2)
    for array in (w, known, odds):
        array.setflags(write=False)
    frozen = b.copy()
    frozen.setflags(write=False)
    return Contrast(w, known, frozen, odds)
