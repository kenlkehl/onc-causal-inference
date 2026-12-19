"""Compact patient-word presence without a clinical glossary or a reference corpus."""

from dataclasses import dataclass

import numpy as np
from numba import njit

from .incidence import Incidence, _array, association, refine, sparse_axes
from .phrases import presence
from .tokens import BINS, _key, _split


@njit(cache=True)
def _tokens(text):
    n = len(text)
    ids = np.empty(n, np.int64)
    value = np.empty(n, np.float64)
    length = _split(text, 0, n, ids, value)
    out = np.empty(length, np.int32)
    k = 0
    for i in range(length):
        if np.isnan(value[i]):
            out[k] = _key(ids[i], 0, 1)
            k += 1
    return out[:k]


def extract(notes):
    terms = []
    for note in notes or ():
        if (
            not isinstance(note["text"], str)
            or not np.isfinite(note["day_from_index"])
            or note["day_from_index"] > 0
        ):
            raise ValueError("expected dated pretreatment observations")
        terms.append(note["text"])
    raw = np.frombuffer("\n".join(terms).encode("utf-8"), dtype=np.uint8)
    return np.unique(_tokens(raw))


def candidates(indicators, limit=4096, minimum=0.02):
    n = len(indicators)
    if n < 16 or not 0 < minimum < 0.5 or not limit > 0:
        raise ValueError("insufficient history")
    count = np.zeros(BINS, dtype=np.int32)
    for item in indicators:
        count[item] += 1
    p = count / n
    ok = np.flatnonzero((p >= minimum) & (p <= 1.0 - minimum))
    order = np.argsort(-p[ok] * (1.0 - p[ok]), kind="stable")
    return ok[order[:limit]].astype(np.int32)


def table(keys, indicators):
    return presence(keys, indicators)


def shrink_graph(r, d, regularization):
    """Limit dominance of redundant terms in the association matrix.

    The median squared row norm under independent column permutations
    estimates how much apparent connectedness noise alone can induce.
    """
    if not np.isfinite(regularization) or regularization <= 0:
        raise ValueError("positive regularization required")
    degree = np.sum(r * r, axis=0)
    baseline = np.median(np.sum(d * d, axis=0))
    weights = np.sqrt(regularization / (regularization + np.maximum(0.0, degree - baseline)))
    return weights


def coordinates(data, *, regularization=0.25, seed=7719, limit=32, cutoff=1.2):
    x = _array(data)
    if not 0.0 <= cutoff <= 6.0:
        raise ValueError("invalid correlation cutoff")
    if x.shape[0] < 16 or not 1 <= x.shape[1] <= 4096 or not 1 <= limit <= 128:
        raise ValueError("need 16 rows and 1 to 4096 terms")
    p = x.mean(0)
    sd = np.sqrt(p * (1.0 - p)).clip(0.05)
    r = association(x, p, sd, cutoff)
    d = association(np.random.default_rng(seed).permuted(x, axis=0), p, sd, cutoff)
    w = shrink_graph(r, d, regularization)
    noise = max(1.0e-8, float(np.linalg.eigvalsh(w[:, None] * d * w[None, :])[-1]))
    value, v = np.linalg.eigh(w[:, None] * r * w[None, :])
    rank = min(limit, int((value > 1.1 * noise).sum()))
    axes = sparse_axes(v[:, ::-1][:, :rank]) * w[:, None] / sd[:, None]
    scale = ((x - p) @ axes).std(0).clip(1.0e-9)
    coeff, bias = refine(x, axes, scale, p)
    return Incidence(p, coeff, np.ones_like(scale), np.full_like(scale, 0.5), noise, bias)


@dataclass
class WordInventory:
    """Learn from binary occurrences in the study. No background required."""

    keys: np.ndarray
    model: Incidence

    @classmethod
    def fit(cls, records, *, width=2048):
        if not 1 <= width <= 4096:
            raise ValueError("invalid vocabulary width")
        rows = [extract(r) for r in records]
        keys = candidates(rows, limit=width)
        if not len(keys):
            return None
        return cls(keys, coordinates(table(keys, rows)))

    def transform(self, records):
        if not len(records):
            return np.empty((0, len(self.model.scales)))
        x = table(self.keys, [extract(r) for r in records])
        return self.model.transform(x)
