"""Context-learned subwords, patient-level counts and observation times.

Each unit in a study vocabulary is a sequence of globally learned
subwords. Counts and dates are measurements of occurrences. There are
no disease, concept, note type or treatment inputs.
"""

from dataclasses import dataclass

import numpy as np

from .segments import OFFSET, Segments, strings


def units(parser):
    m = parser.tokenizer.get_vocab_size()
    parts = [[ord(c) - OFFSET for c in parser.tokenizer.id_to_token(i)] for i in range(m)]
    width = max(map(len, parts))
    ids = np.zeros((m, width), dtype=np.uint16)
    for i, seq in enumerate(parts):
        ids[i, : len(seq)] = seq
    if ids.max() >= parser.input_size:
        raise ValueError("unknown constituent")
    return ids


@dataclass
class Measurement:
    counts: np.ndarray
    days: np.ndarray

    @classmethod
    def transform(cls, parser, data):
        data.validate()
        if len(data.tokens) and (data.tokens.max() >= parser.input_size or data.tokens.min() < 2):
            raise ValueError("wrong vocabulary")
        owners = np.repeat(np.arange(data.n), np.diff(data.patient))
        shape = (data.n, parser.tokenizer.get_vocab_size())
        frequency = np.zeros(shape, np.float32)
        elapsed = np.zeros_like(frequency)
        times = np.log1p(-data.dates.astype(np.float32))
        # Each token in the new language belongs to its source document.
        for start in range(0, len(owners), 512):
            docs = np.arange(start, min(start + 512, len(owners)))
            enc = parser.tokenizer.encode_batch_fast(
                list(strings(data, docs)), add_special_tokens=False
            )
            lengths = np.fromiter((len(row) for row in enc), dtype=np.int64)
            ix = np.repeat(docs, lengths)
            coordinates = owners[ix], np.concatenate([r.ids for r in enc])
            np.add.at(frequency, coordinates, 1.0)
            np.add.at(elapsed, coordinates, times[ix])
        np.divide(elapsed, frequency, where=frequency > 0, out=elapsed)
        return cls(frequency, elapsed)

    def values(self):
        return np.stack([np.log1p(self.counts), self.days], axis=-1).astype(np.float16)


def prepare(data, n, vocab, **kwargs):
    if not 2 <= n <= data.n:
        raise ValueError("need context patients")
    base = data.subset(np.arange(n)) if n < data.n else data
    parser = Segments.fit(base, vocab, **kwargs)
    parts = units(parser)
    values = Measurement.transform(parser, data).values()
    return parts, values
