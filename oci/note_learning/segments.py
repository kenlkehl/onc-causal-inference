"""A second learned BPE on study sequences of auxiliary subwords.

This lossless relabeling uses one symbol per earlier token ID. The algorithm
sees sequences, and has no vocabulary or rules identifying words or fields.
"""

from dataclasses import dataclass

import numpy as np

from .records import Histories

OFFSET = 16384


def strings(data: Histories, indices):
    for j in indices:
        ids = data.tokens[data.ptr[j] : data.ptr[j + 1]]
        yield (ids.astype("<u2") + OFFSET).astype("<u2").tobytes().decode("utf-16le")


@dataclass
class Segments:
    tokenizer: object
    input_size: int

    @classmethod
    def fit(cls, data, size, *, seed=4621, sample=8192, merges=8192):
        from tokenizers import Tokenizer, models, trainers

        data.validate()
        if (
            merges < 1
            or sample < 1
            or size < 3
            or size + OFFSET >= 0xD800
            or len(data.tokens) == 0
            or data.tokens.max() >= size
            or data.tokens.min() < 2
        ):
            raise ValueError("invalid input or token space")
        random = np.random.default_rng(seed)
        order = random.permutation(len(data.dates))[:sample]
        model = Tokenizer(models.BPE())
        # No pre-tokenization. Adjacent learned units can span spaces and
        # punctuation. No merge is allowed to cross a document boundary.
        trainer = trainers.BpeTrainer(
            vocab_size=size + merges,
            min_frequency=4,
            initial_alphabet=[chr(i + OFFSET) for i in range(size)],
            show_progress=False,
            max_token_length=16,
        )
        model.train_from_iterator(strings(data, order), trainer=trainer)
        return cls(model, size)

    def transform(self, data):
        data.validate()
        if data.tokens.size and (data.tokens.max() >= self.input_size or data.tokens.min() < 2):
            raise ValueError("unknown token")
        ptr = np.repeat(np.arange(data.n), np.diff(data.patient))
        m = self.tokenizer.get_vocab_size()
        out = np.zeros((data.n, m), np.float32)
        for start in range(0, len(ptr), 512):
            indices = np.arange(start, min(len(ptr), start + 512))
            docs = list(strings(data, indices))
            encoded = self.tokenizer.encode_batch_fast(docs, add_special_tokens=False)
            # Multiple note boundaries may belong to the same person.
            counts = np.fromiter((len(e) for e in encoded), dtype=np.int64)
            joint = np.concatenate([e.ids for e in encoded])
            owners = np.repeat(ptr[indices], counts)
            np.add.at(out, (owners, joint), 1.0)
        return out
