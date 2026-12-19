"""Discover opposing descriptions from context-only word usage and embeddings.

The signs of the resulting coordinates are arbitrary. No names, assignments
or endpoint data enter fitting. Applicable to binary phrase incidences.
"""

from dataclasses import dataclass

import numpy as np

from .agreement import probability
from .semantic import _select, _unit


def poles(x, z, quality, *, m=220, pool=9):
    """Seed each dictionary entry with a statement and split nearby words.

    Joint use suggests alternative descriptions of a state. Mutually
    exclusive statements suggest alternatives. With a single mention,
    exclusivity alone cannot distinguish same-state from opposite-state
    synonyms. In that case fall back on the general language direction.
    """
    n = x.shape[0]
    p = np.asarray(x.mean(0)).ravel().clip(0.0, 1.0)
    priority = quality * (p * (1 - p)) ** 0.24
    ids = np.argsort(-priority, kind="stable")[:m]
    k = len(ids)
    center = z.mean(0)
    emb = _unit(z - center)
    sim = emb[ids] @ emb.T
    h = np.argsort(-priority, kind="stable")[: min(600, len(p))]
    mat = (x[:, h].T @ x[:, h]).toarray()
    expect = n * p[h, None] * p[h][None, :]
    absence = np.clip((0.48 - (mat + 1.1) / (expect + 1.1)) / 0.34, 0.0, 1.0)
    topical = np.clip((sim[:, h] - 0.09) / 0.28, 0.0, 1.0)
    freq = (0.05 + priority[h] / np.maximum(0.001, priority.max())) ** 0.65
    # Similar states must share alternatives. In a clique even the
    # alternatives exclude one another, so the test should be inconclusive.
    alt = absence[:k] * topical * freq
    second = (alt @ absence.T) / np.maximum(1.0e-6, alt.sum(1, keepdims=True))
    same = np.clip((second - 0.48) / 0.38, 0.0, 1.0) * (1.0 - absence[:k]) * topical * freq
    same[np.arange(k), np.arange(k)] = 0.0
    # Check for co-mentions of different expressions on at least one side.
    reach = same.sum(1)
    supported = (alt * np.clip(1.0 - second, 0.0, 1.0)).sum(1)
    known = np.clip(reach * 1.6, 0.0, 1.0) * np.clip(supported * 1.6, 0.0, 1.0)
    same[np.arange(k), np.arange(k)] = freq[:k]
    alt = alt * np.clip((1.0 - second) * 2.0, 0.0, 1.0)
    best = []
    for w in (same, alt):
        j = np.argsort(-w, axis=1, kind="stable")[:, :pool]
        t = np.take_along_axis(w, j, axis=1)
        t = np.where(t >= 0.24 * t[:, :1], t, 0.0)
        t = t / np.maximum(t.sum(1, keepdims=True), 1.0e-8)
        best.append((h[j], t))
    return center, ids, priority, best, known


def pooled(v, idx, w):
    return (v[idx] * w[..., None]).sum(axis=1)


@dataclass
class Dialect:
    center: np.ndarray
    vectors: np.ndarray
    codes: np.ndarray
    direction: np.ndarray
    prior: np.ndarray
    offset: np.ndarray
    cues: tuple
    threshold: float
    mix: float
    strength: float
    certainty: np.ndarray

    def apply(self, x, z):
        d = self.direction.shape[0]
        if d == 0:
            return np.zeros((x.shape[0], 0)), np.zeros((x.shape[0], 0), bool)
        emb = _unit(z - self.center)
        # Combine the similarity to aliases and the distance to each side.
        sim = emb @ self.vectors.T
        score = 2.0 * probability(z, self.cues)
        group = np.full((len(z), d), -1.0, dtype=np.float32)
        for i in range(self.codes.shape[1]):
            group = np.maximum(group, sim[:, self.codes[:, i]])
        single = sim[:, self.codes[:, 0]]
        group = single + (group - single) * self.certainty[None, :]
        weight = np.clip((group - self.threshold) / 0.18, 0.0, 1.0)
        logits = emb @ self.direction.T
        vote = logits * self.strength
        vote = vote * self.mix + score[:, None] * self.prior[None, :]
        signed = np.tanh(vote)
        mass = x @ weight
        seen = mass > 0.08
        value = (x @ (signed * weight)) / np.maximum(mass, 0.08)
        return value, seen

    @classmethod
    def fit(cls, x, z, quality, cues, *, width=24, threshold=0.30, mix=1.0, strength=10.0, m=208):
        if (
            len(x.shape) != 2
            or z.ndim != 2
            or x.shape[1] != len(z)
            or len(z) != len(quality)
            or not 1 <= m <= 600
            or not len(z)
            or x.shape[0] < 2
            or width < 1
            or not 0.0 <= threshold < 1.0
        ):
            raise ValueError("incompatible inputs")
        if not np.isfinite(z).all() or not np.isfinite(quality).all() or np.any(quality < 0):
            raise ValueError("nonfinite representations")
        center, ids, priority, groups, known = poles(x, z, quality, m=m)
        emb = _unit(z - center)
        (i, wi), (j, wj) = groups
        valid = wj.sum(1) > 0.1
        a = pooled(emb, i, wi)
        b = pooled(emb, j, wj)
        contrast = (a - b) * valid[:, None] * known[:, None]
        orient = np.tanh(2.8 * probability(z, cues))
        q = pooled(orient[:, None], i, wi).ravel() - pooled(orient[:, None], j, wj).ravel()
        prior = np.where((known > 0.0) & valid, 0.85 * q, 1.0)
        indices = np.concatenate(
            [
                ids[:, None],
                np.where(wi > 0.0, i, ids[:, None]),
                np.where(wj > 0.0, j, ids[:, None]),
            ],
            axis=1,
        )

        def make(sel, offset):
            unique, codes = np.unique(indices[sel], return_inverse=True)
            return cls(
                center,
                emb[unique],
                codes.reshape(indices[sel].shape),
                contrast[sel],
                prior[sel],
                offset,
                cues,
                threshold,
                mix,
                strength,
                known[sel],
            )

        model = make(slice(None), None)
        values, seen = model.apply(x, z)
        center_val = (values * seen).sum(0) / np.maximum(1.0, seen.sum(0))
        observed = (values - center_val) * seen
        reliability = quality[ids] * observed.std(0) ** 0.65 * priority[ids] ** 0.35
        reliability *= (1.0 + known) * seen.mean(0) ** 0.25
        chosen = _select(observed, reliability, width)
        return make(chosen, center_val[chosen])

    def transform(self, x, z):
        if not self.direction.size:
            return np.zeros((x.shape[0], 0))
        v, m = self.apply(x, z)
        return (v - self.offset) * m
