"""Study-specific lexical coordinates learned from pre-index records alone.

A background of unrelated histories downweights ubiquitous documentation
patterns. Use context histories to learn the local vocabulary. New patients
only apply the fitted transformation, even when scored one at a time.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit

from .tokens import BINS, tokenize


@njit(cache=True)
def _presence(word, ptr, stamp, last, pos, epoch):
    keys = np.empty(len(word), np.int32)
    repeated = np.zeros(len(word), np.bool_)
    num = 0
    for i in range(len(ptr) - 1):
        for j in range(ptr[i, 0], ptr[i + 1, 0]):
            k = word[j]
            if stamp[k] != epoch:
                keys[num] = k
                stamp[k] = epoch
                last[k] = i
                pos[k] = num
                num += 1
            elif last[k] != i:
                repeated[pos[k]] = True
    return keys[:num].copy(), repeated[:num].copy()


class Reader:
    """Reuses workspace for hashing. One instance per worker."""

    def __init__(self):
        self.stamp = np.full(BINS, -1, dtype=np.int64)
        self.last = np.empty(BINS, dtype=np.int32)
        self.pos = np.empty(BINS, dtype=np.int32)
        self.epoch = 0

    def __call__(self, notes):
        (word, _, _, ptr), _ = tokenize(notes)
        self.epoch += 1
        return _presence(word, ptr, self.stamp, self.last, self.pos, self.epoch)


@dataclass
class Background:
    count: np.ndarray
    size: int

    @classmethod
    def learn(cls, records):
        size = 0
        counts = np.zeros(BINS, dtype=np.int32)
        read = Reader()
        for notes in records:
            keys, _ = read(notes)
            counts[keys] += 1
            size += 1
        if size < 2:
            raise ValueError("insufficient background")
        return cls(counts, size)

    def save(self, path):
        keys = np.flatnonzero(self.count).astype(np.int32)
        np.savez_compressed(path, keys=keys, counts=self.count[keys], size=self.size, bins=BINS)

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as f:
            if int(f["bins"]) != BINS or int(f["size"]) < 2:
                raise ValueError("incompatible reference")
            out = np.zeros(BINS, np.int32)
            out[f["keys"]] = f["counts"]
            if not (out >= 0).all() or not (out <= f["size"]).all():
                raise ValueError("invalid frequencies")
            return cls(out, int(f["size"]))


def presence(keys, rows):
    index = np.full(BINS, -1, dtype=np.int32)
    index[keys] = np.arange(len(keys))
    x = np.zeros((len(rows), len(keys)), dtype=np.float32)
    for i, k in enumerate(rows):
        use = index[k]
        x[i, use[use >= 0]] = 1.0
    return x


def local_terms(rows, background, limit=1536):
    """Only context patients determine document counts and vocabulary."""
    n = len(rows)
    if n < 10 or limit < 1:
        raise ValueError("need at least ten context records")
    doc = np.zeros(BINS, dtype=np.int32)
    repeat = np.zeros_like(doc)
    for row, again in rows:
        doc[row] += 1
        repeat[row[again]] += 1
    idx = np.flatnonzero((doc >= max(5, n * 0.012)) & (doc <= n * 0.955))
    p = doc[idx] / n
    q = (background.count[idx] + 1.0) / (background.size + 2.0)
    excess = np.maximum(np.log(p / q), 0.0)
    multiple = repeat[idx] / doc[idx]
    # Give moderately rare terms and repeated terms a chance to enter.
    score = (p * (1 - p)) ** 0.36 * excess**0.65 * (0.6 + multiple) ** 0.4
    keep = np.argsort(-score, kind="stable")[:limit]
    take = keep[score[keep] > 0.0]
    keys = idx[take].astype(np.int32)
    x = presence(keys, [z[0] for z in rows])
    return keys, x, score[take], multiple[take]


@dataclass
class PhraseBasis:
    keys: np.ndarray
    center: np.ndarray
    weights: np.ndarray

    @classmethod
    def fit(cls, records, background, width=32, **kw):
        read = Reader()
        observed = [read(r) for r in records]
        keys, x, s, m = local_terms(observed, background)
        return cls.learn(keys, x, s, m, width=width, **kw)

    @classmethod
    def learn(cls, keys, x, quality, multiple, *, width=32, method="cluster"):
        if (
            x.ndim != 2
            or x.shape[1] != len(keys)
            or width < 1
            or len(x) < 10
            or method not in ("cluster", "terms", "contrast")
        ):
            raise ValueError("invalid phrase dictionary")
        center = x.mean(0, dtype=np.float64)
        scale = np.sqrt(center * (1.0 - center))
        if np.any(scale < 0.001) or not np.isfinite(scale).all():
            raise ValueError("invalid word occurrence")
        z = ((x - center) / scale).astype(np.float32)
        corr = (z.T @ z) / len(z)
        np.clip(corr, -1.0, 1.0, out=corr)
        if len(keys):
            opposite = np.maximum(0.0, -corr.min(1))
            evidence = (
                quality * (0.45 + opposite + 0.3 * multiple) if method == "contrast" else quality
            )
        else:
            return cls(keys, center, np.empty((0, 0)))
        out = []
        used = np.zeros(len(keys))
        for _ in range(width):
            value = evidence * np.maximum(0.0, 1.0 - used**2) ** 2
            j = int(value.argmax())
            if value[j] < 0.001:
                break
            scores = corr[:, j]
            coef = np.zeros(len(keys))
            coef[j] = 1.0
            if method != "terms":
                cluster = np.sign(scores) * np.maximum(abs(scores) - 0.34, 0.0) ** 2
                wt = quality * cluster
                wt[j] = 0
                coef += wt / max(0.01, np.abs(wt).sum())
            direction = corr @ coef
            length = max(np.sqrt(max(0.0, coef @ direction)), 1.0e-6)
            used = np.maximum(used, np.abs(direction) / length)
            used[j] = 1.0
            out.append(coef / (scale * length))
        if not out:
            return cls(keys[:0], center[:0], np.empty((0, 0)))
        matrix = np.column_stack(out)
        active = (matrix != 0).any(1)
        return cls(keys[active], center[active], matrix[active])

    def transform(self, records):
        read = Reader()
        observed = [read(notes)[0] for notes in records]
        return self.project(presence(self.keys, observed))

    def project(self, x, keys=None):
        if keys is not None:
            idx = {k: i for i, k in enumerate(keys)}
            x = x[:, np.asarray([idx[k] for k in self.keys], dtype=int)]
        return (x - self.center) @ self.weights
