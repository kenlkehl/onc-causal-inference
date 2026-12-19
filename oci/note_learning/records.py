"""Efficient sampling of nonoverlapping note views, without clinical parsing."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Histories:
    tokens: np.ndarray
    ptr: np.ndarray
    dates: np.ndarray
    patient: np.ndarray

    def validate(self):
        if (
            self.patient.ndim != 1
            or len(self.patient) < 2
            or self.patient[0] != 0
            or self.patient[-1] != len(self.dates)
            or (np.diff(self.patient) < 0).any()
            or self.ptr.ndim != 1
            or len(self.ptr) != len(self.dates) + 1
            or self.ptr[0] != 0
            or self.ptr[-1] != len(self.tokens)
            or (np.diff(self.ptr) <= 0).any()
            or self.dates.ndim != 1
            or not np.isfinite(self.dates).all()
            or (self.dates > 0).any()
            or self.tokens.ndim != 1
            or self.tokens.dtype.kind not in "iu"
        ):
            raise ValueError("invalid patient, note or token indexing")

    @property
    def n(self):
        return len(self.patient) - 1

    @classmethod
    def load(cls, folder: Path, digest: str, split):
        with np.load(folder / "records.npz", allow_pickle=False) as f:
            if str(f["sha"]) != digest or str(f["split"]) != split:
                raise ValueError("incorrect vocabulary or patient partition")
            t = np.memmap(folder / "tokens.bin", dtype="<u2", mode="r")
            cohort = cls(t, f["tokens"], f["days"], f["notes"])
            ids = f["patients"]
        cohort.validate()
        if len(ids) != cohort.n or len(np.unique(ids)) != len(ids):
            raise ValueError("patient identifiers disagree")
        return cohort, ids

    def subset(self, indices):
        """Materialize just these histories, preserving their input order."""
        ix = np.asarray(indices)
        if (
            ix.dtype.kind not in "iu"
            or ix.ndim != 1
            or len(ix) == 0
            or np.any(ix < 0)
            or np.any(ix >= self.n)
            or len(np.unique(ix)) != len(ix)
        ):
            raise ValueError("expected unique patient positions")
        counts = np.diff(self.patient)[ix]
        docs = np.concatenate([np.arange(self.patient[i], self.patient[i + 1]) for i in ix])
        words = np.concatenate(
            [self.tokens[self.ptr[self.patient[i]] : self.ptr[self.patient[i + 1]]] for i in ix]
        )
        rows = Histories(
            words,
            np.r_[0, np.diff(self.ptr)[docs].cumsum()],
            self.dates[docs],
            np.r_[0, counts.cumsum()],
        )
        rows.validate()
        return rows

    def sample(self, rng, ix, count):
        """Split once at the *note* level. Never put a note in both parts."""
        ix = np.asarray(ix)
        if (
            ix.dtype.kind not in "iu"
            or ix.ndim != 1
            or not len(ix)
            or ix.min() < 0
            or ix.max() >= self.n
        ):
            raise ValueError("invalid patient positions")
        n = self.patient[ix + 1] - self.patient[ix]
        if count < 1 or (n < 2).any() or len(ix) != len(set(ix)):
            raise ValueError("need at least two notes, one patient per pair")
        ranks = rng.random((len(ix), int(n.max())))
        ranks[np.arange(ranks.shape[1]) >= n[:, None]] = 2.0
        order = np.argsort(ranks, axis=1)
        remainder = np.arange(count)[None, :]
        take = []
        for v in [0, 1]:
            positions = v + 2 * (remainder % ((n[:, None] + 1 - v) // 2))
            take.append(order[np.arange(len(ix))[:, None], positions] + self.patient[ix, None])
        return np.stack(take)

    def windows(self, length):
        n = (np.diff(self.ptr) + length - 1) // length
        j = np.repeat(np.arange(len(n)), n)
        k = np.arange(len(j)) - (np.cumsum(n) - n)[j]
        patient = np.repeat(np.arange(self.n), np.diff(self.patient))[j]
        return j, k, patient

    def take(self, docs, number, length):
        starts = self.ptr[docs] + number * length
        end = self.ptr[docs + 1]
        index = starts[..., None] + np.arange(length)
        words = self.tokens[np.minimum(end[..., None] - 1, index)].astype(np.int32)
        words[index >= end[..., None]] = 0
        total = (end - self.ptr[docs] + length - 1) // length
        days = np.stack((-self.dates[docs], number, total), axis=-1).astype(np.float32)
        return words, days

    def batch(self, rng, ix, count, length):
        docs = self.sample(rng, ix, count)
        size = self.ptr[docs + 1] - self.ptr[docs]
        chosen = rng.integers((size + length - 1) // length)
        return self.take(docs, chosen, length)


def encode_histories(histories, tokenizer):
    """Use every nonempty document as supplied. Missing text has no windows."""
    counts = []
    pieces = []
    days = []
    lens = []
    for notes in histories:
        notes = [] if notes is None else notes
        before = len(days)
        for doc in notes:
            if (
                not isinstance(doc["text"], str)
                or not np.isfinite(doc["day_from_index"])
                or doc["day_from_index"] > 0
            ):
                raise ValueError("expected dated pretreatment text")
            if not doc["text"].strip():
                continue
            encoded = tokenizer.encode(doc["text"], add_special_tokens=False).ids
            if not encoded or min(encoded) < 2 or max(encoded) >= 65536:
                raise ValueError("invalid tokenization")
            pieces.append(np.array(encoded, dtype=np.uint16))
            days.append(float(doc["day_from_index"]))
            lens.append(len(encoded))
        counts.append(len(days) - before)
    tokens = np.concatenate(pieces) if pieces else np.zeros(0, np.uint16)
    result = Histories(
        tokens,
        np.r_[0, np.cumsum(lens, dtype=np.int64)],
        np.asarray(days, np.float32),
        np.r_[0, np.cumsum(counts, dtype=np.int64)],
    )
    result.validate()
    return result
