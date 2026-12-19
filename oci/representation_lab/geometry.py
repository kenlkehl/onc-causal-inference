"""Retain geometry and non-Gaussian directions of an embedding.

Fit exclusively on the available context covariates. Evaluate independence
proposals on historical rows omitted from that proposal. The density score
is a working criterion and does not assume it can identify arbitrary sources.
"""

from dataclasses import dataclass, replace
from math import log

import numpy as np
from scipy.special import ndtr

from oci.estimator_lab.basis import sources

from .patient_axes import complete


def predictive_scores(train, validation, bins=16):
    """Log density ratio to a standard normal using held-out rank-bin counts."""
    if (
        train.ndim != 2
        or validation.ndim != 2
        or not train.shape[1]
        or train.shape[1] != validation.shape[1]
        or not 2 <= bins <= 128
        or min(len(train), len(validation)) < 2
        or not np.isfinite(train).all()
        or not np.isfinite(validation).all()
    ):
        raise ValueError("incompatible historical coordinates")

    def counts(x):
        ranks = np.minimum((ndtr(x) * bins).astype(int), bins - 1)
        offsets = ranks + bins * np.arange(x.shape[1])
        return np.bincount(offsets.ravel(), minlength=x.shape[1] * bins).reshape(
            -1, bins
        )

    fraction = (counts(train) + 0.5) / (len(train) + 0.5 * bins)
    return (counts(validation) * np.log(fraction * bins)).sum(axis=1)


def whiten(x):
    mu = x.mean(axis=0)
    z = x - mu
    s = z.T @ z / len(x)
    val, pc = np.linalg.eigh(s)
    if val.min() <= max(1e-12, val.max() * 1e-8):
        raise ValueError("need a full rank embedding")
    return mu, s, pc[:, ::-1], pc[:, ::-1] / np.sqrt(val[::-1])


@dataclass(frozen=True)
class Geometry:
    center: np.ndarray
    principal: np.ndarray
    directions: np.ndarray
    evidence: np.ndarray
    accepted: np.ndarray

    @property
    def fraction(self):
        return float(np.mean(self.accepted))

    def apply(self, x, mode):
        if (
            x.ndim != 2
            or x.shape[1] != len(self.center)
            or not np.isfinite(x).all()
            or mode not in ("principal", "partial")
        ):
            raise ValueError("invalid new measurements or extrapolation")
        return (x - self.center) @ (
            self.principal if mode == "principal" else self.directions
        )

    def study(self, study, mode):
        p = len(self.center)
        if study.embedded != p or mode not in ("principal", "partial", "union"):
            raise ValueError("incompatible dense block")

        def transform(x):
            u = x[:, -p:]
            new = self.apply(u, "principal" if mode == "union" else mode)
            parts = [x[:, :-p], new]
            if mode == "union":
                parts.append(u)
            return np.column_stack(parts)

        return replace(
            study,
            x=transform(study.x),
            query=transform(study.query),
            embedded=p if mode == "union" else 0,
        )


def fit(x, *, seed=81477):
    """Fit a rank-preserving map using a fixed split independent of outcomes."""
    x = np.asarray(x, dtype=np.float64)
    if (
        x.ndim != 2
        or not x.shape[1]
        or len(x) < max(80, 2 * x.shape[1])
        or not np.isfinite(x).all()
    ):
        raise ValueError("need enough complete patient vectors")
    d = x.shape[1]
    train, valid = np.split(
        np.random.default_rng(seed).permutation(len(x)), [2 * len(x) // 3]
    )
    mu, _, _, inv = whiten(x[train])
    z = (x[train] - mu) @ inv
    proposal, _ = sources(z, len(train))
    rotate = z.T @ proposal / len(train)
    weight = inv @ rotate
    new = (x[valid] - mu) @ weight
    score = predictive_scores(proposal, new)
    accepted = score > log(20 * d)
    center, cov, axes, _ = whiten(x)
    # Preserve every input direction. Fill the unclaimed part of the
    # embedding with the high-variance directions of the residual.
    if accepted.any():
        directions = complete(cov, weight[:, accepted], d)
    else:
        directions = axes
    return Geometry(center, axes, directions, score, accepted)


def average(dense, principal, weight):
    """Interpolate arm means. The scale is common to both predictions."""
    if (
        dense.shape != principal.shape
        or dense.ndim != 2
        or dense.shape[1] != 2
        or not 0 <= weight <= 1
        or not np.isfinite(dense).all()
        or not np.isfinite(principal).all()
    ):
        raise ValueError("incompatible predictions")
    return weight * dense + (1.0 - weight) * principal
