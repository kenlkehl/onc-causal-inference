"""Discover kinds of documentation and how each varies in time.

The inputs contain no note-type field. Cluster whole notes using text alone,
then summarize the timing of each kind of note. No choice about the
association with treatment is made here.
"""

from dataclasses import dataclass

import numpy as np
from numba import njit

from .tokens import tokenize


@njit(cache=True)
def _hash(word, ptr, width):
    x = np.zeros((len(ptr) - 1, width), np.float32)
    for j in range(len(x)):
        l, r = ptr[j, 0], ptr[j + 1, 0]
        for i in range(l, r):
            k = word[i]
            loc = k % width
            sign = 1.0 if (k // width) % 2 else -1.0
            # A document opening can carry information about its use.
            x[j, loc] += sign * (2.0 if i < l + 16 else 1.0)
    for j in range(len(x)):
        for k in range(width):
            z = x[j, k]
            x[j, k] = np.sign(z) * np.log1p(abs(z))
    return x


def documents(records, width):
    if not len(records):
        raise ValueError("no histories")
    texts = []
    days = []
    for items in records:
        if items:
            (word, _, _, ptr), day = tokenize(items)
            texts.append(_hash(word, ptr, width))
            days.append(day)
        else:
            days.append(np.empty(0))
    count = np.array([len(z) for z in days])
    x = np.vstack(texts) if texts else np.empty((0, width), np.float32)
    return x, -np.concatenate(days), count


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.0e-6)


def fit_spherical(z, k, *, steps=18, seed=742671):
    """Fit spherical k-means on a bounded random subsample of notes."""
    rng = np.random.default_rng(seed)
    z = z[rng.choice(len(z), min(24576, len(z)), replace=False)]
    chosen = [z[rng.integers(len(z))]]
    gap = np.ones(len(z)) * 2.0
    for _ in range(1, k):
        gap = np.minimum(gap, 1.0 - z @ chosen[-1])
        mass = np.where(gap > 1.0e-5, gap, 0.0)
        if mass.sum() < 1.0e-6:
            break
        idx = rng.choice(len(z), p=mass / mass.sum())
        chosen.append(z[idx])
    center = np.stack(chosen)
    for _ in range(steps):
        idx = (z @ center.T).argmax(1)
        result = norm(
            np.stack([z[idx == j].sum(0) for j in range(len(center)) if np.any(idx == j)])
        )
        if len(center) == len(result) and np.allclose(center, result, atol=1.0e-6):
            break
        center = result
    return center


@dataclass
class VisitTopics:
    offset: np.ndarray
    axes: np.ndarray
    scale: float

    @classmethod
    def fit(cls, records, *, k=12, width=384):
        if k < 1 or width < 1:
            raise ValueError("invalid number of topics or bins")
        count = np.asarray([len(r) if r else 0 for r in records], dtype=int)
        limit = 262144
        if count.sum() <= limit:
            obs = documents(records, width)
            model = cls.learn(*obs, k=k)
            return model, model.read(*obs)
        # Bound the memory for long histories. A simple random sample of
        # individual context notes provides the topic fit, all notes supply
        # the patient features. Sampling never uses a query patient.
        select = np.sort(np.random.default_rng(805561).choice(count.sum(), limit, replace=False))
        sample = []
        offset = 0
        for row, num in zip(records, count, strict=True):
            left, right = np.searchsorted(select, [offset, offset + num])
            if right > left:
                sample.append([row[j - offset] for j in select[left:right]])
            offset += num
        model = cls.learn(*documents(sample, width), k=k)
        return model, model.transform(records)

    @classmethod
    def learn(cls, x, age, count, *, k):
        if sum(count) != len(x) or len(x) != len(age) or len(x) < 2:
            raise ValueError("need more observations")
        offset = x.mean(0)
        z = norm(x - offset)
        center = fit_spherical(z, k)
        scale = max(1.0, float(np.median(age)))
        return cls(offset, center, scale)

    def read(self, x, age, count):
        m = len(self.axes) + 1
        out = np.zeros((len(count), m, 4))
        if len(x):
            # Score with identical arithmetic for single histories and
            # batches, including when two topics are tied.
            z = norm(x - self.offset)
            topic = np.einsum("id,jd->ij", z, self.axes).argmax(1) + 1
            patient = np.repeat(np.arange(len(count)), count)
            out[:, :, 3] = np.inf
            for kind in [np.zeros_like(topic), topic]:
                np.add.at(out[:, :, 0], (patient, kind), 1.0)
                np.add.at(out[:, :, 1], (patient, kind), np.exp(-age / self.scale))
                np.add.at(out[:, :, 2], (patient, kind), np.exp(-age * 4 / self.scale))
                np.minimum.at(out[:, :, 3], (patient, kind), age)
            out[:, :, 3] = np.minimum(out[:, :, 3] / self.scale, 8.0)
        out[count == 0] = np.nan
        return np.log1p(out).reshape(len(count), -1)

    def transform(self, records):
        # Transform each patient independently. The shared vocabulary
        # comes solely from the preceding fit.
        pieces = []
        for i in range(0, len(records), 256):
            pieces.append(self.read(*documents(records[i : i + 256], len(self.offset))))
        if not pieces:
            return np.empty((0, 4 * (1 + len(self.axes))))
        return np.vstack(pieces)
