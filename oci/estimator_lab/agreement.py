"""Learn which anonymous statements express the same state from co-mentions.

Requires a frozen general polarity model and sentence embeddings. All fits
use only context patients. The query side handles wording not present in
context through the same language features.
"""

from dataclasses import dataclass

import numpy as np

from .semantic import _select, _unit


def probability(z, cues):
    center, beta = cues
    return z @ beta - center @ beta


def weight(z, center, prot, t):
    sim = _unit(z - center) @ prot.T
    return np.clip((sim - t) / 0.16, 0.0, 1.0)


def smooth(x, w, b, *, iterations=2, prior=0.55):
    """Average prior scores with evidence in distinct, nearby expressions.

    Subtract the contribution of the statement itself. Presence of a
    statement is counted at most once per history. Without co-occurrences
    the default orientation remains unchanged.
    """
    freq = np.asarray(x.sum(0)).ravel()[:, None]
    norm = x.T @ (x @ w) - freq * w
    norm = np.maximum(norm, 0.0)
    strength = prior * freq
    out = b
    for _ in range(iterations):
        q = out * w
        total = x.T @ (x @ q) - freq * q
        out = (strength * b + total) / np.maximum(1.0e-4, norm + strength)
        out = np.where(norm < 1.0e-5, b, out)
    return out


def aggregate(x, w, b):
    m = x @ w
    value = x @ (w * b)
    seen = m > 0.10
    return np.where(seen, value / np.maximum(m, 0.10), 0.0), seen


@dataclass
class Agreement:
    center: np.ndarray
    vectors: np.ndarray
    threshold: float
    cues: tuple
    threshold_score: np.ndarray
    slope: np.ndarray
    known_weight: np.ndarray
    known_sign: np.ndarray
    origin: np.ndarray

    @classmethod
    def fit(
        cls,
        x,
        z,
        quality,
        cues,
        *,
        width=24,
        t=0.34,
        candidates=256,
        refine=0.0,
        iteration=0,
        center_score=0.0,
        diverse=False,
    ):
        if x.shape[1] != len(z) or len(z) != len(quality) or not len(z) or width < 1:
            raise ValueError("incompatible statement features")
        prob = np.asarray(x.mean(0)).ravel()
        priority = quality * np.clip(prob * (1.0 - prob), 0.0, 0.25) ** 0.24
        idx = np.argsort(-priority, kind="stable")[:candidates]
        center = z.mean(0)
        prot = _unit(z[idx] - center)
        w = weight(z, center, prot, t)
        mass = w * np.sqrt(prob[:, None])
        mass /= np.maximum(mass.sum(0), 1.0e-5)
        if refine:
            # Increase the chance of matching another expression by
            # representing a neighborhood with multiple common statements.
            proto = _unit(mass.T @ _unit(z - center))
            prot = _unit(prot * (1.0 - refine) + proto * refine)
            w = weight(z, center, prot, t)
            mass = w * np.sqrt(prob[:, None])
            mass /= np.maximum(mass.sum(0), 1.0e-5)
        score = probability(z, cues)[:, None]
        intercept = (mass * score).sum(0) * center_score
        slope = 2.0
        prior = np.tanh(slope * (score - intercept))
        signed = smooth(x, w, prior, iterations=iteration)
        values, seen = aggregate(x, w, signed)
        origin = values.sum(0) / np.maximum(seen.sum(0), 1.0)
        data = (values - origin) * seen
        reliability = quality[idx] * data.std(0) ** 0.65 * priority[idx] ** 0.35
        if diverse:
            reliability *= seen.mean(0) ** 0.6
        ids = _select(data, reliability, width)
        return cls(
            center,
            prot[ids],
            t,
            cues,
            intercept[ids],
            slope,
            w[:, ids],
            signed[:, ids],
            origin[ids],
        )

    def transform(self, x, z):
        """Supply extra embeddings in the same order as extra query columns."""
        k = len(self.known_sign)
        if len(z) + k != x.shape[1]:
            raise ValueError("unaligned statement dictionary")
        w, b = self.known_weight, self.known_sign
        if len(z):
            w = np.vstack([w, weight(z, self.center, self.vectors, self.threshold)])
            signed = np.tanh(
                self.slope * (probability(z, self.cues)[:, None] - self.threshold_score)
            )
            b = np.vstack([b, signed])
        values, seen = aggregate(x, w, b)
        return (values - self.origin) * seen
