"""Discover measurements from word choice conditional on its local context.

The fit sees pre-index text alone. Each possible one-token gap has a left
and a right neighbor, or the note boundary. Counts of fills conditional on
such pairs provide a patient-level score for a local multinomial model.
"""

from dataclasses import dataclass

import numpy as np
from numba import njit

from oci.note_learning.records import Histories

from . import local_contrast


def validate(records, vocab):
    records.validate()
    if (
        records.tokens.dtype.kind not in "iu"
        or not 1 < vocab < 2**20
        or (
            len(records.tokens)
            and (records.tokens.max() >= vocab or records.tokens.min() < 0)
        )
    ):
        raise ValueError("token outside the fitted vocabulary")


def sample(records, n, vocab, limit, seed):
    """Return a bounded sample of observed gap keys and center words."""
    validate(records, vocab)
    if n < 2 or n > records.n or limit < 1:
        raise ValueError("invalid context sample")
    pointers = records.ptr[: records.patient[n] + 1]
    length = int(pointers[-1])
    if length < 2:
        raise ValueError("too few context tokens")
    if limit >= length:
        at = np.arange(length)
    else:
        at = np.sort(np.random.default_rng(seed).choice(length, limit, replace=False))
    seq = records.tokens[:length]
    doc = np.searchsorted(pointers, at, side="right") - 1
    left = np.where(
        pointers[doc] == at, np.int64(vocab), seq[np.maximum(0, at - 1)]
    ).astype(np.int64)
    right = np.where(
        pointers[doc + 1] == at + 1,
        np.int64(vocab),
        seq[np.minimum(length - 1, at + 1)],
    ).astype(np.int64)
    return left * (vocab + 1) + right, seq[at].astype(np.int64)


def shortlist(keys, words, vocab, size, fills):
    """Focus on gaps where the word can vary and many people might be seen."""
    if size < 1 or fills < 2:
        raise ValueError("invalid dictionary size")
    pairs, n = np.unique(keys * vocab + words, return_counts=True)
    group = pairs // vocab
    word = pairs % vocab
    topics, start, idx = np.unique(group, return_index=True, return_inverse=True)
    idx = idx.ravel()
    freq = np.add.reduceat(n, start)
    gain = freq - np.add.reduceat(n.astype(float) ** 2, start) / freq
    ix = np.flatnonzero(gain > 0)
    keep = ix[np.argsort(-gain[ix], kind="stable")[:size]]
    if not len(keep):
        raise ValueError("no variable gaps")
    # Within each context order candidate fills by descending count. Unused
    # alternatives are coded as -1, which no subword can match.
    order = np.lexsort((word, -n, idx))
    rank = np.arange(len(order)) - start[idx[order]]
    choices = np.full((len(topics), fills), -1, np.int32)
    use = rank < fills
    choices[idx[order[use]], rank[use]] = word[order[use]]
    return topics[keep], choices[keep]


@njit(cache=True)
def _count(tokens, ptr, patients, vocab, topics, choices):
    # Last column counts opportunities, including unlisted alternatives.
    index = {v: i for i, v in enumerate(topics)}
    result = np.zeros((len(patients) - 1, len(topics), choices.shape[1] + 1), np.int32)
    for i in range(len(patients) - 1):
        for j in range(patients[i], patients[i + 1]):
            start = ptr[j]
            end = ptr[j + 1]
            for pos in range(start, end):
                left = vocab if pos == start else int(tokens[pos - 1])
                right = vocab if pos + 1 == end else int(tokens[pos + 1])
                key = np.int64(left * (vocab + 1) + right)
                if key not in index:
                    continue
                c = index[key]
                result[i, c, -1] += 1
                for h in range(choices.shape[1]):
                    if choices[c, h] == tokens[pos]:
                        result[i, c, h] += 1
                        break
    return result


def train_prob(counts):
    totals = counts.sum(axis=0, dtype=float)
    if (
        (counts < 0).any()
        or (counts[:, :, :-1].sum(-1) > counts[:, :, -1]).any()
        or (totals[:, -1] <= 0).any()
    ):
        raise ValueError("invalid word counts")
    p = totals[:, :-1] / totals[:, [-1]]
    freq = (counts[:, :, -1] > 0).mean(0)
    return p, freq


def values(counts, prob, coverage, *, condition):
    """Opportunity-adjusted residuals or comparisons with raw log-counts."""
    x = counts[:, :, :-1].astype(np.float32)
    total = counts[:, :, [-1]].astype(np.float32)
    if (
        x.shape[1:] != prob.shape
        or prob.shape[:1] != coverage.shape
        or (x < 0).any()
        or (x.sum(2) > total[:, :, 0]).any()
        or not np.isfinite(prob).all()
        or (prob < 0).any()
        or (prob.sum(1) > 1.000001).any()
        or not np.isfinite(coverage).all()
        or (coverage <= 0).any()
        or (coverage > 1).any()
    ):
        raise ValueError("inconsistent local dictionary")
    if condition:
        # Independent multinomial sampling gives covariance I-sqrt(p)sqrt(p)'
        # after dividing by sqrt(n*p), restricted to the alternatives we keep.
        z = (x - total * prob.astype(np.float32)) / np.sqrt(
            np.maximum(total, 1) * np.maximum(prob.astype(np.float32), 0.01)
        )
    else:
        z = np.log1p(x)
    z /= np.sqrt(np.maximum(coverage.astype(np.float32), 0.05))[:, None]
    return np.clip(z, -6, 6).reshape(len(x), -1) + 6.0


@dataclass
class Dictionary:
    vocab: int
    topics: np.ndarray
    choices: np.ndarray
    prob: np.ndarray
    coverage: np.ndarray

    @classmethod
    def fit(
        cls,
        records: Histories,
        n,
        vocab,
        *,
        size=2048,
        fills=4,
        limit=1048576,
        seed=601221,
    ):
        keys, words = sample(records, n, vocab, limit, seed)
        topics, choices = shortlist(keys, words, vocab, size, fills)
        counts = _count(
            records.tokens, records.ptr, records.patient, vocab, topics, choices
        )
        p, freq = train_prob(counts[:n])
        return cls(vocab, topics, choices, p, freq), counts

    def transform(self, records, condition=True):
        validate(records, self.vocab)
        counts = _count(
            records.tokens,
            records.ptr,
            records.patient,
            self.vocab,
            self.topics,
            self.choices,
        )
        return values(counts, self.prob, self.coverage, condition=condition)


def encode(records, n, vocab, *, size=2048, device="cpu", width=64):
    book, counts = Dictionary.fit(records, n, vocab, size=size)
    out = {}
    for kind in ("counts", "choice"):
        x = values(counts, book.prob, book.coverage, condition=kind == "choice")
        # All entries were shifted above zero. Fitting subtracts the same
        # column means on every subject. No historical language normalization.
        orient = local_contrast.fit(
            x[:n], np.zeros(x.shape[1]), width=width, device=device, floor=1.0
        )["phrase"]
        out["view_" + kind] = orient.apply(x)
    return out, book
