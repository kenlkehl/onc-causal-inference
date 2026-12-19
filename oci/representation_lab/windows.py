"""Keep exact PFN numbers and neighboring subwords in separate channels.

This extractor assumes the project's lossless byte-level vocabulary. It
deliberately inherits the original HTR number detector's conventions. No
terms, standard units, code lists or clinical measurement labels are inputs.
"""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from oci.models.htr_number_summary import HTR_NUMBER_MAX_VALUE, HTR_NUMBER_PATTERN


@dataclass(frozen=True)
class Windows:
    words: np.ndarray
    amount: np.ndarray
    day: np.ndarray
    patient: np.ndarray

    def validate(self, vocabulary):
        if (
            self.patient.ndim != 1
            or len(self.patient) < 2
            or self.patient[0] != 0
            or self.patient.dtype.kind not in "iu"
            or (self.patient[1:] < self.patient[:-1]).any()
            or self.patient[-1] != len(self.amount)
            or self.words.ndim != 2
            or self.words.shape[1] < 2
            or self.words.shape[1] % 2 != 0
            or len(self.words) != len(self.amount)
            or self.words.dtype.kind not in "iu"
            or self.words.min(initial=0) < 0
            or self.words.max(initial=0) >= vocabulary
            or self.amount.ndim != 1
            or self.day.shape != self.amount.shape
            or not np.isfinite(self.day).all()
            or not np.isfinite(self.amount).all()
            or self.day.max(initial=0) > 0
            or self.amount.min(initial=0) < 0
        ):
            raise ValueError("invalid quantities, dates or patient index")

    @classmethod
    def concatenate(cls, batches):
        def cat(field):
            return np.concatenate([getattr(b, field) for b in batches])

        return cls(
            cat("words"),
            cat("amount"),
            cat("day"),
            np.r_[
                0,
                np.cumsum(
                    np.concatenate([np.diff(b.patient) for b in batches]),
                    dtype=np.int64,
                ),
            ],
        )

    def subset(self, rows):
        if (
            rows.ndim != 1
            or rows.dtype.kind not in "iu"
            or rows.min() < 0
            or rows.max() >= len(self.patient) - 1
        ):
            raise ValueError("invalid patient indices")
        n = self.patient[rows + 1] - self.patient[rows]
        ptr = np.r_[0, np.cumsum(n, dtype=np.int64)]
        idx = np.arange(ptr[-1]) + np.repeat(self.patient[rows] - ptr[:-1], n)
        return Windows(self.words[idx], self.amount[idx], self.day[idx], ptr)


def widths(vocabulary):
    size = vocabulary.get_vocab_size()
    if not 3 <= size <= 32768:
        raise ValueError("unexpected byte vocabulary")
    return np.array(
        [len(vocabulary.id_to_token(i)) for i in range(size)], dtype=np.int32
    )


def mentions(vocabulary, length, tokens, bounds):
    """Align original character spans with token ranges ending before stop.

    Byte-level token lengths count UTF-8 bytes. Match positions count Unicode
    characters. Check every document before translating between the two.
    """
    if (
        bounds.ndim != 1
        or not len(bounds) > 1
        or bounds[0] != 0
        or bounds[-1] != len(tokens)
        or (np.diff(bounds) <= 0).any()
        or tokens.min() < 2
        or tokens.max() >= len(length)
    ):
        raise ValueError("need complete nonempty dated records")
    ids = [tokens[i:j].tolist() for i, j in pairwise(bounds)]
    notes = vocabulary.decode_batch(ids, skip_special_tokens=False)
    ends = np.cumsum(length[tokens], dtype=np.int64)
    expected = np.diff(np.r_[0, ends[bounds[1:] - 1]])
    if not np.array_equal([len(s.encode("utf8")) for s in notes], expected):
        raise ValueError("vocabulary does not give a lossless byte correspondence")
    # A hard newline prevents a number from continuing in another note.
    text = "\n".join(notes)
    ends += np.repeat(np.arange(len(notes)), np.diff(bounds))
    matches = [
        (
            m.start(),
            m.end(),
            min(float(m.group().replace(",", "")), HTR_NUMBER_MAX_VALUE),
        )
        for m in HTR_NUMBER_PATTERN.finditer(text)
    ]
    if not matches:
        return np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.float32)
    m = np.asarray(matches)
    pos = m[:, :2].astype(np.int64)
    if not text.isascii():
        buffer = np.frombuffer(text.encode("utf8"), dtype=np.uint8)
        chars = np.r_[np.flatnonzero(buffer & 192 != 128), len(buffer)]
        pos = chars[pos]
    start = np.searchsorted(ends, pos[:, 0], side="right")
    stop = np.searchsorted(ends, pos[:, 1], side="left") + 1
    # The optional leading space in byte-level tokenization can be a
    # separate piece or part of the first digit token. Preserve an identical
    # representation under either segmentation and never cross a note edge.
    space = vocabulary.token_to_id("Ġ")
    if space is None:
        raise ValueError("expected byte-level space token")
    previous_slot = ends[start] - length[tokens[start]] == pos[:, 0]
    within_note = start > bounds[np.searchsorted(bounds[1:], start, side="right")]
    previous_space = tokens[np.maximum(start - 1, 0)] == space
    start -= previous_slot & within_note & previous_space
    if (start >= stop).any() or (stop[:-1] > start[1:]).any() or stop[-1] > len(tokens):
        raise ValueError("overlapping or truncated numbers")
    return start, stop, m[:, 2].astype(np.float32)


def extract(vocabulary, length, tokens, bounds, *, radius):
    """Replace each full numeric span by a single marker before taking context."""
    if radius < 1:
        raise ValueError("need surrounding tokens")
    start, stop, value = mentions(vocabulary, length, tokens, bounds)
    doc = np.searchsorted(bounds[1:], start, side="right")
    if (stop > bounds[doc + 1]).any():
        raise ValueError("number crossing record boundary")
    change = np.zeros(len(tokens) + 1, dtype=np.int32)
    np.add.at(change, start + 1, 1)
    np.add.at(change, stop, -1)
    keep = np.cumsum(change[:-1]) == 0
    compact = tokens[keep]
    offset = np.r_[0, keep.cumsum(dtype=np.int64)]
    center = offset[start]
    compact[center] = 1
    lo, hi = offset[bounds[doc]], offset[bounds[doc + 1]]
    cols = np.r_[np.arange(-radius, 0), np.arange(1, radius + 1)]
    ix = center[:, None] + cols
    valid = (ix >= lo[:, None]) & (ix < hi[:, None])
    surrounding = np.where(valid, compact[ix.clip(0, len(compact) - 1)], 0).astype(
        np.int16
    )
    return surrounding, value, doc


def recover(records, vocabulary, *, radius=6, block=512):
    records.validate()
    if block < 1 or radius < 1:
        raise ValueError("invalid extractor configuration")
    length = widths(vocabulary)
    words, values, time = [], [], []
    sizes = np.zeros(len(records.dates), np.int64)
    for j in range(0, len(sizes), block):
        ptr = records.ptr[j : j + block + 1]
        raw = records.tokens[ptr[0] : ptr[-1]]
        w, v, doc = extract(vocabulary, length, raw, ptr - ptr[0], radius=radius)
        words.append(w)
        values.append(v)
        time.append(records.dates[j + doc])
        sizes[j : j + len(ptr) - 1] = np.bincount(doc, minlength=len(ptr) - 1)
    if not words:
        return Windows(
            np.zeros((0, 2 * radius), np.int16),
            np.empty(0, np.float32),
            np.empty(0, np.float32),
            np.zeros(records.n + 1, np.int64),
        )
    result = Windows(
        np.concatenate(words),
        np.concatenate(values),
        np.concatenate(time).astype(np.float32),
        np.r_[0, sizes.cumsum()][records.patient],
    )
    result.validate(len(length))
    return result
