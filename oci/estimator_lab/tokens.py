"""Generic tokenizer for learning lexical and numeric features from dated notes.

No clinical dictionary or predefined lab names. Hashes select columns in a
vocabulary fitted to other patients. A number contributes to several local
contexts, allowing synonyms, different word orders, and partial templates.
The hashing and the summaries are lossy. This is a research featurizer.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit

BINS = 2**22
MASK = BINS - 1


@njit(cache=True)
def _key(a, b, kind):
    # Domain separation keeps a title distinct from a word in body text.
    h = (a * 1000003 + b * 1299709 + kind * 3283439) & 0xFFFFFFFF
    h ^= h >> 16
    h = (h * 0x45D9F3B) & 0xFFFFFFFF
    return (h ^ (h >> 16)) & MASK


@njit(cache=True)
def _split(b, l, r, token, value):
    i = l
    n = 0
    while i < r:
        a = int(b[i])
        if (65 <= a <= 90) or (97 <= a <= 122) or a >= 128:
            h = 98771
            while i < r:
                c = int(b[i])
                if 65 <= c <= 90:
                    c += 32
                elif not (97 <= c <= 122 or c >= 128):
                    break
                h = (h * 257 + c) & 0xFFFFFFFF
                i += 1
            token[n] = h
            value[n] = np.nan
            n += 1
        elif 48 <= a <= 57:
            x = 0.0
            while i < r and 48 <= b[i] <= 57:
                x = min(1.0e8, x * 10 + int(b[i]) - 48)
                i += 1
            if i + 1 < r and b[i] == 46 and 48 <= b[i + 1] <= 57:
                i += 1
                step = 0.1
                while i < r and 48 <= b[i] <= 57:
                    x += step * (int(b[i]) - 48)
                    i += 1
                    step *= 0.1
            token[n] = 111
            value[n] = x
            n += 1
        else:
            i += 1
    return n


@njit(cache=True)
def _scan(b, offsets):
    # At most one token per byte. Use small, reusable per-note workspaces.
    size = (offsets[1:] - offsets[:-1]).max() + 3
    token = np.empty(size, np.int64)
    value = np.empty(size, np.float64)
    n = len(offsets) - 1
    word_id = np.empty(len(b) * 4, np.int32)
    num_id = np.empty(len(b) * 4, np.int32)
    num_val = np.empty(len(b) * 4, np.float32)
    ptr = np.zeros((n + 1, 2), np.int64)
    nw, nv = 0, 0
    for j in range(n):
        m = _split(b, offsets[j], offsets[j + 1], token, value)
        for i in range(m):
            a = token[i - 1] if i else 7
            c = token[i]
            word_id[nw] = _key(c, 0, 1)
            word_id[nw + 1] = _key(a, c, 2)
            nw += 2
            if i < 5:
                word_id[nw] = _key(a, c, 3)
                nw += 1
            if np.isfinite(value[i]):
                u = token[i - 2] if i >= 2 else 7
                z = token[i + 1] if i + 1 < m else 11
                # Lexicalize small integers too. Ages, identifiers, dates
                # and large values do not become unique word tokens.
                if value[i] <= 16 and value[i] == int(value[i]):
                    word_id[nw] = _key(a, int(value[i]), 4)
                    nw += 1
                num_id[nv] = _key(a, 0, 5)
                num_id[nv + 1] = _key(u, a, 6)
                num_id[nv + 2] = _key(0, z, 7)
                num_id[nv + 3] = _key(a, z, 8)
                num_val[nv : nv + 4] = np.arcsinh(value[i])
                nv += 4
        ptr[j + 1, 0] = nw
        ptr[j + 1, 1] = nv
    return word_id[:nw], num_id[:nv], num_val[:nv], ptr


def tokenize(notes):
    if not notes:
        raise ValueError("at least one dated note is required")
    day = np.array([row["day_from_index"] for row in notes], np.float64)
    if (day > 0).any() or not np.isfinite(day).all():
        raise ValueError("invalid or post-index notes")
    chunks = [row["text"].encode("utf-8") for row in notes]
    offset = np.cumsum([0] + list(map(len, chunks))).astype(np.int64)
    b = np.frombuffer(b"".join(chunks), dtype=np.uint8)
    if not len(b):
        raise ValueError("all notes blank")
    return _scan(b, offset), day


@njit(cache=True)
def _channels(keys, nums, val, ptr, day, lookup, numeric, words, anchors, recent, side, k):
    # Full history plus two disjoint views for self-supervision if requested.
    d = words + recent + 5 * anchors + 4
    totals = np.zeros((k, d), np.float32)
    dates = np.full((k, anchors, 2), np.inf, np.float64)
    for i in range(len(day)):
        age = -day[i]
        for b in range(k):
            if b and b != side[i]:
                continue
            x = totals[b]
            x[-4] += 1
            x[-3] += np.exp(-age / 30.0)
            x[-2] += np.exp(-age / 180.0)
            x[-1] = max(x[-1], age)
            for p in range(ptr[i, 0], ptr[i + 1, 0]):
                wid = lookup[keys[p]]
                if wid >= 0:
                    x[wid] += 1.0
                    if wid < recent:
                        x[words + wid] += np.exp(-age / 45.0)
            for p in range(ptr[i, 1], ptr[i + 1, 1]):
                idx = numeric[nums[p]]
                if idx < 0:
                    continue
                start = words + recent + 5 * idx
                y = val[p]
                x[start] += 1
                x[start + 1] += y
                if age < dates[b, idx, 0]:
                    dates[b, idx, 0] = age
                    x[start + 2] = y
                if -age < dates[b, idx, 1]:
                    dates[b, idx, 1] = -age
                    x[start + 3] = y
                x[start + 4] += y * y
    for x in totals:
        for j in range(words + recent):
            x[j] = np.log1p(x[j])
        for j in range(anchors):
            i = words + recent + 5 * j
            c = x[i]
            if c:
                x[i + 1] /= c
                x[i + 3] = x[i + 2] - x[i + 3]
                x[i + 4] = np.sqrt(max(0.0, x[i + 4] / c - x[i + 1] ** 2))
                x[i] = np.log1p(c)
            else:
                x[i + 1 : i + 5] = np.nan
        for i in range(d - 4, d):
            x[i] = np.log1p(x[i])
    return totals


@dataclass
class Vocabulary:
    words: np.ndarray
    anchors: np.ndarray
    recent: int

    def __post_init__(self):
        def expand(keys):
            if (
                keys.ndim != 1
                or len(np.unique(keys)) != len(keys)
                or not (0 <= keys).all()
                or not (keys < BINS).all()
            ):
                raise ValueError("invalid vocabulary")
            out = np.full(BINS, -1, np.int32)
            out[keys] = np.arange(len(keys))
            return out

        if not 0 <= self.recent <= len(self.words):
            raise ValueError("invalid time channel")
        self.left = expand(self.words)
        self.right = expand(self.anchors)

    @property
    def dimension(self):
        return len(self.words) + self.recent + 5 * len(self.anchors) + 4

    def transform(self, notes, rng=None):
        tokens, day = tokenize(notes)
        n = len(day)
        if rng is not None and n < 2:
            raise ValueError("two views require at least two notes")
        side = (
            np.zeros(n, dtype=np.int32)
            if rng is None
            else 1 + rng.permutation(n).astype(np.int32) % 2
        )
        return _channels(
            *tokens,
            day,
            self.left,
            self.right,
            len(self.words),
            len(self.anchors),
            self.recent,
            side,
            1 if rng is None else 3,
        )

    def save(self, path):
        np.savez_compressed(
            path, version=1, words=self.words, anchors=self.anchors, recent=self.recent
        )

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as data:
            if int(data["version"]) != 1:
                raise ValueError("unrecognized version")
            return cls(data["words"], data["anchors"], int(data["recent"]))
