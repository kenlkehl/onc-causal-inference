"""A reference distribution of language learned without storing histories.

A unit of a local vocabulary is identified by the sequence of subwords
which produced it. Local vocabularies have distinct merge tables. A unit
without a local merge has count zero even if the string can be found in
the source text. This deliberately estimates background use of the UNIT.
"""

from dataclasses import dataclass

import numpy as np


def identities(parts):
    if (
        parts.ndim != 2
        or not len(parts)
        or parts.dtype.kind not in "iu"
        or parts.min() < 0
        or parts.max() >= 32768
    ):
        raise ValueError("invalid merge alphabet")
    # The global tokenizer reserves 0 for padding. It cannot occur inside
    # any learned sequence. A possible all-zero row denotes the pad unit.
    if np.any((parts[:, 1:] != 0) & (parts[:, :-1] == 0)):
        raise ValueError("padding inside an expression")
    keys = [tuple(row[: np.count_nonzero(row)].tolist()) for row in parts]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate term")
    return keys


@dataclass
class Reference:
    tokenizer: str
    moments: dict
    n: int

    @classmethod
    def collect(cls, tokenizer, studies):
        moments = {}
        people = 0
        for units, raw in studies:
            if (
                raw.ndim != 3
                or raw.shape[1:] != (len(units), 2)
                or len(raw) < 2
                or not np.isfinite(raw).all()
                or raw.min() < 0
            ):
                raise ValueError("invalid study counts")
            values = raw[:, :, 0].astype(np.float32)
            s1 = values.sum(0, dtype=np.float64)
            s2 = np.square(values).sum(0, dtype=np.float64)
            for token, u, v in zip(identities(units), s1, s2, strict=True):
                if u > 0:
                    a, b = moments.get(token, (0.0, 0.0))
                    moments[token] = a + u, b + v
            people += len(raw)
        if not moments:
            raise ValueError("empty reference")
        return cls(tokenizer, moments, people)

    @classmethod
    def combine(cls, groups):
        people = 0
        moments = {}
        tokenizer = None
        for group in groups:
            if tokenizer is None:
                tokenizer = group.tokenizer
            if tokenizer != group.tokenizer:
                raise ValueError("incompatible vocabularies")
            people += group.n
            for token, (u, v) in group.moments.items():
                a, b = moments.get(token, (0.0, 0.0))
                moments[token] = a + u, b + v
        if not moments:
            raise ValueError("no background families")
        return cls(tokenizer, moments, people)

    def stats(self, parts):
        pairs = np.array(
            [self.moments.get(k, (0.0, 0.0)) for k in identities(parts)], dtype=np.float64
        )
        avg, second = (pairs / self.n).T
        return np.column_stack([avg, np.maximum(second - avg**2, 0.0)]).astype(np.float32)

    def save(self, path):
        keys = sorted(self.moments)
        table = np.zeros((len(keys), max(map(len, keys))), np.uint16)
        for i, k in enumerate(keys):
            table[i, : len(k)] = k
        values = np.asarray([self.moments[k] for k in keys])
        with open(path, "xb") as f:
            np.savez_compressed(f, tokenizer=self.tokenizer, units=table, moments=values, n=self.n)

    @classmethod
    def load(cls, path, tokenizer):
        with np.load(path, allow_pickle=False) as f:
            if (
                set(f.files) != {"n", "tokenizer", "units", "moments"}
                or str(f["tokenizer"]) != tokenizer
            ):
                raise ValueError("invalid reference vocabulary")
            keys = identities(f["units"])
            sums = f["moments"]
            n = int(f["n"])
        if n < 2 or sums.shape != (len(keys), 2) or not np.isfinite(sums).all() or sums.min() < 0:
            raise ValueError("invalid reference statistics")
        return cls(tokenizer, dict(zip(keys, sums, strict=True)), n)
