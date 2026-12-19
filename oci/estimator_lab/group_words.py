"""Learn collections of phrases that express a common anonymous attribute.

The estimates use context co-occurrence and ordinary sentence embeddings.
A positive feature need not mean a positive clinical finding. No assignments
or patient targets enter this module. This version is a development model.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from oci.estimator_lab.agreement import probability
from oci.estimator_lab.semantic import _select, _unit


def groups(x, z, quality, *, count=384, pool=16):
    n = x.shape[0]
    p = np.asarray(x.mean(axis=0)).ravel().astype(float)
    priority = quality * np.maximum(p * (1.0 - p), 0.0) ** 0.24
    ids = np.argsort(-priority, kind="stable")[:count]
    prob = p[ids]
    nxy = (x[:, ids].T @ x[:, ids]).toarray().astype(float)
    base = np.outer(prob, prob) * n
    # Pairs that should have co-occurred often under independence.
    # For a single mention, a clique is informative about topic only.
    trust = expit((base - 4) / 1.5)
    exclusivity = trust * np.clip((0.40 - (nxy + 0.6) / (base + 0.6)) / 0.29, 0, 1)
    center = z.mean(0)
    emb = _unit(z[ids] - center)
    topical = np.clip((emb @ emb.T - 0.08) / 0.35, 0, 1)
    freq = np.minimum(1, 4 * priority[ids] / max(float(priority.max()), 1.0e-5))
    opposition = exclusivity * topical * freq[None]
    shared = (opposition @ exclusivity.T) / np.maximum(0.1, opposition.sum(1)[:, None])
    related = np.maximum(shared, exclusivity)
    spread = np.minimum(1, opposition.sum(1)[:, None] / 1.5)
    related = related * topical * freq[None] * spread
    np.fill_diagonal(related, 1.0)
    subset = np.argsort(-related, axis=1, kind="stable")[:, :pool]
    rank = np.take_along_axis(related, subset, axis=1)
    keep = rank > 0.45
    mask = np.zeros_like(related, bool)
    np.put_along_axis(mask, subset, keep, axis=1)
    return center, ids, emb, priority[ids], mask, exclusivity


def orient(mask, exclusion, prior):
    # Infer the two sides of a potentially bipartite set from its exclusion
    # graph. A uniformly exclusive clique supplies no such orientation.
    x = np.zeros(mask.shape)
    confidence = np.zeros(len(mask))
    for j, row in enumerate(mask):
        k = int(row.sum())
        h = prior[row]
        if k < 3:
            x[j, row] = h
            continue
        d = exclusion[np.ix_(row, row)]
        center = d - d.mean(0)
        a = center.mean(1)
        g = -(center - a[:, None])
        w, s = np.linalg.eigh(g)
        vec = s[:, -1]
        if vec @ h < 0:
            vec = -vec
        informative = (w[-1] - max(w[-2], 1.0)) / max(0.0001, w[-1])
        v = np.clip(informative / 0.54, 0.0, 1.0)
        confidence[j] = v
        sign = np.tanh(vec * np.sqrt(k) * 2.4)
        x[j, row] = v * sign + (1 - v) * h
    return x.astype(np.float32), confidence.astype(np.float32)


@dataclass
class StatementGroups:
    center: np.ndarray
    vectors: np.ndarray
    cue: tuple
    mask: np.ndarray
    signs: np.ndarray
    confidence: np.ndarray
    location: np.ndarray
    threshold: float
    strength: float
    fraction: float

    def evidence(self, x, z):
        if (
            z.ndim != 2
            or z.shape[1] != len(self.center)
            or x.shape[1] != len(z)
            or not np.isfinite(z).all()
        ):
            raise ValueError("unexpected query vocabulary")
        if len(self.mask) == 0:
            return np.zeros((x.shape[0], 0)), np.zeros((x.shape[0], 0), bool)
        sim = _unit(z - self.center) @ self.vectors.T
        base = np.tanh(self.strength * probability(z, self.cue))
        # Assign more mass to a specific match than to diffuse resemblance
        # to several unrelated topics. Different queries never compete.
        top = sim.max(1)
        elig = expit((sim - self.threshold) / 0.045)
        elig *= np.exp(np.minimum(0.0, (sim - top[:, None]) / 0.08))
        numerical = elig @ self.signs.T
        mass = elig @ self.mask.T
        smooth = numerical / np.maximum(mass, 1e-5)
        phi = self.fraction * np.maximum(self.confidence, 0.25)[None, :]
        vote = (1 - phi) * base[:, None] + phi * smooth
        support = np.minimum(mass, 1.0)
        seen = x @ support
        measured = seen > 0.15
        value = (x @ (support * vote)) / np.maximum(0.15, seen)
        return value.astype(np.float32), measured

    @classmethod
    def fit(
        cls, x, z, quality, cue, *, width=24, threshold=0.46, strength=4.0, fraction=0.55, count=384
    ):
        if (
            x.shape[1] != len(z)
            or z.ndim != 2
            or len(quality) != len(z)
            or x.shape[0] < 2
            or not len(z)
        ):
            raise ValueError("invalid data")
        if not np.isfinite(z).all() or not np.isfinite(quality).all() or np.any(quality < 0):
            raise ValueError("invalid semantic input")
        if not 0 <= fraction <= 1 or not 0 <= threshold <= 1 or width < 1 or count < 1:
            raise ValueError("invalid options")
        center, ids, v, score, m, e = groups(x, z, quality, count=count)
        sign, conf = orient(m, e, np.tanh(strength * probability(z[ids], cue)))
        temp = cls(
            center,
            v,
            cue,
            m.astype(np.float32),
            sign,
            conf,
            np.zeros(len(v)),
            threshold,
            strength,
            fraction,
        )
        a, seen = temp.evidence(x, z)
        center_a = (a * seen).sum(0) / np.maximum(1.0, seen.sum(0))
        values = (a - center_a) * seen
        relevance = score * values.std(0) ** 0.65 * (1 + 0.4 * conf) * seen.mean(0) ** 0.25
        keep = _select(values, relevance, width)
        return cls(
            center,
            v,
            cue,
            m[keep].astype(np.float32),
            sign[keep],
            conf[keep],
            center_a[keep],
            threshold,
            strength,
            fraction,
        )

    def transform(self, x, z):
        a, seen = self.evidence(x, z)
        return (a - self.location) * seen
