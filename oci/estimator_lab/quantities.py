"""Study-local discovery of repeated quantitative observations in free text.

The only inputs are dated pretreatment note strings. Compare summaries
from disjoint sets of dates. If both halves give a similar estimate of
a quantity or how it changed, keep it as a candidate measurement.
"""

from dataclasses import dataclass

import numpy as np
from numba import njit

from .tokens import BINS, _key, _split


@njit(cache=True)
def _signed(b, left, right, begin):
    # Values from a simple decimal scanner. Treat a separated '-' before
    # a number as a minus. Hyphenated identifiers and dates are ambiguous.
    i = left
    while i < right and not 48 <= b[i] <= 57:
        i += 1
    start = i
    fraction = i > left and b[i - 1] == 46 and (i == left + 1 or not 48 <= b[i - 2] <= 57)
    if fraction:
        start -= 1
    negative = (
        start > begin
        and b[start - 1] == 45
        and (start == begin + 1 or b[start - 2] in (9, 10, 13, 32, 40, 58, 61, 91))
    )
    x = 0.0
    if not fraction:
        while i < right and 48 <= b[i] <= 57:
            x = min(1.0e9, x * 10 + int(b[i]) - 48)
            i += 1
        if i + 1 < right and b[i] == 46 and 48 <= b[i + 1] <= 57:
            i += 1
            fraction = True
    if fraction:
        scale = 0.1
        while i < right and 48 <= b[i] <= 57:
            x += scale * (int(b[i]) - 48)
            i += 1
            scale *= 0.1
    return (-x if negative else x), i


@njit(cache=True)
def _extract(b, ptr, days):
    size = (ptr[1:] - ptr[:-1]).max() + 3
    words = np.empty(size, np.int64)
    values = np.empty(size, np.float64)
    indices = np.empty(4 * len(b), np.int32)
    trace = np.empty((len(b), 2), np.float64)
    pos = 0
    for j in range(len(days)):
        head = ptr[j]
        n = _split(b, head, ptr[j + 1], words, values)
        for i in range(n):
            if not np.isfinite(values[i]):
                continue
            v, head = _signed(b, head, ptr[j + 1], ptr[j])
            a = words[i - 1] if i else 7
            c = words[i + 1] if i + 1 < n else 11
            u = words[i - 2] if i >= 2 else 7
            indices[4 * pos] = _key(a, 0, 5)
            indices[4 * pos + 1] = _key(u, a, 6)
            indices[4 * pos + 2] = _key(0, c, 7)
            indices[4 * pos + 3] = _key(a, c, 8)
            trace[pos, 0] = days[j]
            trace[pos, 1] = np.arcsinh(v)
            pos += 1
    return indices[: 4 * pos].copy(), trace[:pos].copy()


@njit(cache=True)
def _clauses(b, ptr, days):
    # Four nearest word types on either side in the same punctuation
    # span. Do not cross another number looking for extra anchors.
    size = (ptr[1:] - ptr[:-1]).max() + 3
    words = np.empty(size, np.int64)
    values = np.empty(size, np.float64)
    indices = np.empty(4 * len(b), np.int32)
    trace = np.empty((len(b), 2), np.float64)
    pos = 0
    for j in range(len(days)):
        begin = ptr[j]
        for boundary in range(begin, ptr[j + 1] + 1):
            if boundary < ptr[j + 1]:
                byte = b[boundary]
                if byte == 46 and boundary + 1 < ptr[j + 1] and 48 <= b[boundary + 1] <= 57:
                    continue
                if byte not in (10, 13, 33, 44, 46, 59, 63, 124):
                    continue
            head = begin
            n = _split(b, begin, boundary, words, values)
            for i in range(n):
                if not np.isfinite(values[i]):
                    continue
                v, head = _signed(b, head, boundary, begin)
                start = pos * 4
                indices[start : start + 4] = -1
                seen = 0
                left = True
                right = True
                for offset in range(1, 6):
                    for ptr0 in (i - offset, i + offset):
                        if ptr0 < 0 or ptr0 >= n:
                            continue
                        if np.isfinite(values[ptr0]):
                            if ptr0 < i:
                                left = False
                            else:
                                right = False
                            continue
                        if (ptr0 < i and not left) or (ptr0 > i and not right):
                            continue
                        key = _key(words[ptr0], 0, 9)
                        duplicate = False
                        for k in range(start, start + seen):
                            if key == indices[k]:
                                duplicate = True
                        if not duplicate and seen < 4:
                            indices[start + seen] = key
                            seen += 1
                trace[pos, 0] = days[j]
                trace[pos, 1] = np.arcsinh(v)
                pos += 1
            begin = boundary + 1
    return indices[: pos * 4].copy(), trace[:pos].copy()


def extract(history, *, phrases=False):
    if not history:
        return np.empty(0, np.int32), np.empty((0, 2))
    days = np.asarray([h["day_from_index"] for h in history], float)
    if not np.isfinite(days).all() or np.any(days > 0):
        raise ValueError("need finite pretreatment dates")
    order = np.argsort(days, kind="stable")
    text = [history[i]["text"].replace("−", "-").encode("utf-8") for i in order]
    ptr = np.cumsum([0] + [len(t) for t in text])
    scan = _clauses if phrases else _extract
    return scan(np.frombuffer(b"".join(text), np.uint8), ptr, days[order])


@njit(cache=True)
def _accumulate(s, t, v):
    s[0] += 1.0
    s[1] += t
    s[2] += t * t
    s[3] += t**3
    s[4] += t**4
    s[5] += v
    s[6] += v * t
    s[7] += v * t * t


@njit(cache=True)
def _profile(s, store):
    # Constant, centered linear and orthogonalized quadratic projections.
    # Normalize by the empirical length of each time basis in this patient.
    n = s[0]
    if n < 1:
        return
    m = s[1] / n
    x = s[5] / n
    store[0] = x
    var = s[2] / n - m * m
    if n < 2 or var < 1.0e-12:
        return
    z = s[6] / n - m * x
    store[1] = z / np.sqrt(var)
    if n < 3:
        return
    beta = (s[3] / n - m * s[2] / n) / var
    orth = s[4] / n - (s[2] / n) ** 2 - beta * beta * var
    if orth > 1.0e-10:
        store[2] = (s[7] / n - s[2] * x / n - beta * z) / np.sqrt(orth)


@njit(cache=True)
def _row(keys, trace, inv, buf, split):
    p = len(buf)
    if not len(trace):
        return
    active = np.empty(p, np.int32)
    gathered = np.zeros((p, 2))
    moments = np.zeros((p, 3 if split else 1, 8))
    t0 = trace[0, 0]
    scale = max(1.0, trace[-1, 0] - t0)
    count = 0
    for j in range(len(trace)):
        for k in range(4 * j, 4 * j + 4):
            if keys[k] < 0:
                continue
            p0 = inv[keys[k]]
            if p0 < 0:
                continue
            if gathered[p0, 0] == 0:
                active[count] = p0
                count += 1
            gathered[p0, 0] += 1
            gathered[p0, 1] += trace[j, 1]
        if j + 1 < len(trace) and trace[j + 1, 0] == trace[j, 0]:
            continue
        t = (trace[j, 0] - t0) / scale
        for i in range(count):
            v = active[i]
            value = gathered[v, 1] / gathered[v, 0]
            part = int(moments[v, 0, 0]) % 2
            _accumulate(moments[v, 0], t, value)
            if split:
                _accumulate(moments[v, 1 + part], t, value)
            gathered[v, 0] = 0.0
            gathered[v, 1] = 0.0
        count = 0
    for k in range(len(moments)):
        for j in range(moments.shape[1]):
            _profile(moments[k, j], buf[k, j])


def measures(rows, keys, split=True):
    values = np.full((len(rows), len(keys), 3 if split else 1, 3), np.nan, dtype=np.float32)
    index = np.full(BINS, -1, np.int32)
    index[keys] = np.arange(len(keys))
    for i, (ids, traces) in enumerate(rows):
        _row(ids, traces, index, values[i], split)
    return values


def dictionary(rows, limit=512):
    total = np.zeros(BINS, np.int32)
    repeat = np.zeros(BINS, np.int32)
    for ids, _ in rows:
        k, c = np.unique(ids[ids >= 0], return_counts=True)
        total[k] += 1
        repeat[k[c > 1]] += 1
    use = np.flatnonzero(repeat >= max(16, 0.01 * len(rows)))
    scores = repeat[use] + 0.25 * total[use]
    return use[np.argsort(-scores, kind="stable")[:limit]]


def reliability(measured):
    """Stability after splitting distinct dates in alternating order.

    For the patients with both estimates, the leading term is the
    correlation between the two estimates, penalized for their relative
    dispersions. Shrink weak evidence and prefer wider coverage.
    """
    left, right = measured[:, :, 1].astype(float), measured[:, :, 2].astype(float)
    mask = np.isfinite(left) & np.isfinite(right)
    n = mask.sum(0)

    def center(x):
        mu = np.where(mask, x, 0.0).sum(0) / n.clip(1)
        return np.where(mask, x - mu, 0.0)

    l, r = center(left), center(right)
    a, b = (l * l).sum(0), (r * r).sum(0)
    rho = 2 * (l * r).sum(0) / (a + b).clip(1.0e-10)
    enough = (n >= max(24, 0.02 * len(left))) & (np.minimum(a, b) > n * 1.0e-8)
    score = np.maximum(rho - 2.0 / np.sqrt(n.clip(1)), 0.0) * np.sqrt(n / max(1, len(left)))
    return np.where(enough, score, 0.0)


def choose(full, rank, limits, cutoff=0.85):
    # Use all context dates to avoid keeping many versions of a feature
    # seen through overlapping word windows. Compare only shared rows.
    keys = []
    parts = []
    selected = []
    scores = []
    n = len(full)
    for k, width in enumerate(limits):
        kept = 0
        for j in np.argsort(-rank[:, k], kind="stable"):
            if kept >= width or rank[j, k] <= 0.03:
                break
            v = full[:, j, k].astype(float)
            ok = True
            for other in selected:
                valid = np.isfinite(v) & np.isfinite(other)
                if valid.sum() < max(15, 0.025 * n):
                    continue
                a = v[valid]
                b = other[valid]
                a = a - a.mean()
                b = b - b.mean()
                norm = np.sqrt((a @ a) * (b @ b))
                if norm > 1.0e-11 and abs(a @ b) > cutoff * norm:
                    ok = False
                    break
            if ok:
                selected.append(v)
                keys.append(j)
                parts.append(k)
                scores.append(rank[j, k])
                kept += 1
    return np.array(keys, dtype=int), np.array(parts, dtype=int), np.array(scores)


@dataclass
class Quantities:
    """A learned set of recurring numerical patterns, levels and changes."""

    keys: np.ndarray
    parts: np.ndarray
    index: np.ndarray
    quality: np.ndarray
    phrases: bool = False

    @classmethod
    def learn(cls, rows, *, limits=(32, 24, 12), limit=512, phrases=False):
        if len(limits) != 3 or min(limits) < 0 or not 1 <= limit <= 2048 or sum(limits) > 256:
            raise ValueError("invalid numeric basis size")
        d = dictionary(rows, limit)
        observed = measures(rows, d)
        rank = reliability(observed)
        j, k, score = choose(observed[:, :, 0], rank, limits)
        keys, index = np.unique(d[j], return_inverse=True)
        return cls(keys, k, index, score, phrases), observed[:, j, 0, k]

    @classmethod
    def fit(cls, context, *, phrases=False, **settings):
        return cls.learn(
            [extract(r, phrases=phrases) for r in context], phrases=phrases, **settings
        )

    def read(self, rows):
        observed = measures(rows, self.keys, False)
        return observed[:, self.index, 0, self.parts]

    def transform(self, records):
        return self.read([extract(r, phrases=self.phrases) for r in records])
