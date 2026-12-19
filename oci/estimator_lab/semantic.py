"""Anonymous features learned from recurring statements and sentence vectors.

Only the context determines the prototypes, relative wording frequencies,
the chosen columns and their offsets. A patient may have multiple reports.
The optional English direction encodes generic polarity, without a list of
diagnoses or an indication of which variables a response depends on.
"""

from dataclasses import dataclass

import numpy as np


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.0e-6)


def _select(x, weights, width):
    x = x - x.mean(0)
    x = _unit(x.T)
    corr = x @ x.T
    chosen = []
    overlap = np.zeros(len(x))
    for _ in range(min(width, len(x))):
        score = weights * np.maximum(0, 1.0 - overlap**2) ** 2
        j = int(score.argmax())
        if score[j] < 1.0e-4:
            break
        chosen.append(j)
        overlap = np.maximum(overlap, np.abs(corr[j]))
        overlap[j] = 1.0
    return np.asarray(chosen, dtype=int)


def _evidence(x, z, center, proto, threshold, polarity, method):
    k = _unit(z - center) @ proto.T
    weights = np.clip((k - threshold) / 0.2, 0.0, 1.0)
    mass = x @ weights
    if method == "topic":
        return np.minimum(mass, 1.0), np.ones_like(mass, dtype=bool)
    if method == "direction":
        c, b = polarity
        prob = np.tanh((z @ b - (c @ b)) * 2.0)
        weighted = x @ (weights * prob[:, None])
        return weighted / np.maximum(0.1, mass), mass > 0.1
    raise ValueError("unknown evidence rule")


@dataclass
class Neighborhood:
    center: np.ndarray
    vectors: np.ndarray
    offset: np.ndarray
    method: str
    threshold: float
    polarity: tuple | None

    @classmethod
    def fit(
        cls,
        x,
        z,
        quality,
        *,
        method="topic",
        polarity=None,
        candidates=256,
        width=48,
        threshold=0.34,
    ):
        if (
            x.shape[1] != len(z)
            or len(z) != len(quality)
            or width < 1
            or not 0 <= threshold < 1
            or candidates < 1
        ):
            raise ValueError("unexpected dimensions or settings")
        if not np.isfinite(z).all() or not np.isfinite(quality).all():
            raise ValueError("nonfinite values")
        if method == "direction" and polarity is None:
            raise ValueError("direction needs generic language cues")
        if x.shape[0] < 2 or x.shape[1] < 1:
            raise ValueError("need context patients and statements")
        prob = np.asarray(x.mean(axis=0)).ravel()
        priority = quality * np.clip(prob * (1 - prob), 0, 0.25) ** 0.24
        ids = np.argsort(-priority, kind="stable")[:candidates]
        center = z.mean(0)
        proto = _unit(z[ids] - center)
        value, seen = _evidence(x, z, center, proto, threshold, polarity, method)
        offset = (value * seen).sum(0) / np.maximum(seen.sum(0), 1.0)
        data = (value - offset) * seen
        weight = quality[ids] * data.std(0) ** 0.65 * priority[ids] ** 0.35
        keep = _select(data, weight, width)
        return cls(center, proto[keep], offset[keep], method, threshold, polarity)

    def transform(self, x, z):
        value, seen = _evidence(
            x, z, self.center, self.vectors, self.threshold, self.polarity, self.method
        )
        return (value - self.offset) * seen
