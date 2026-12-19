"""Tokenize all distinct notes with a local pretrained model's vocabulary.

Duplicate detection is exact on the complete sequence of source token IDs.
Encoded documents are shared between paired wording conditions to save
computation. All mappings back to the original records are retained.
"""

import argparse
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from oci.note_learning.reader import vocabulary
from oci.note_learning.records import Histories

from .confirm_models import digest
from .history import DEVELOP
from .raw_histories import split


def unique(data):
    keys = {}
    examples = []
    inverse = []
    for h in data:
        index = np.empty(len(h.dates), dtype=np.int64)
        for i, (start, end) in enumerate(zip(h.ptr[:-1], h.ptr[1:], strict=True)):
            raw = h.tokens[start:end].tobytes()
            j = keys.get(raw)
            if j is None:
                j = len(examples)
                keys[raw] = j
                examples.append((h, i))
            index[i] = j
        inverse.append(index)
    return examples, inverse


def build(a):
    base = a.data / "tokenizer.json"
    other = a.model / "tokenizer.json"
    source = vocabulary(base)
    target = Tokenizer.from_file(str(other))
    target.no_padding()
    target.no_truncation()
    # Clinical text is treated as data, including any literal control tokens.
    target.encode_special_tokens = True
    sha = digest(base)
    token = digest(other)
    step = time.monotonic()
    indices = split(a.root, "develop")
    for i in a.indices:
        key = DEVELOP[i]
        folder = a.out / key
        folder.mkdir(parents=True, exist_ok=True)
        file = folder / "input.npz"
        if file.exists():
            with np.load(file) as f:
                if str(f["vocabulary"]) != token or str(f["base"]) != sha:
                    raise ValueError("changed vocabulary")
                np.testing.assert_array_equal(f["patients"], indices[i][1])
            continue
        data = []
        groups = ["develop", "indirect"]
        maps = {}
        for gp in groups:
            docs, rows = Histories.load(a.data / gp / key, sha, gp)
            order = np.argsort(rows)
            aligned = order[np.searchsorted(rows[order], indices[i][1])]
            np.testing.assert_array_equal(indices[i][1], rows[aligned])
            docs = docs.subset(aligned)
            data.append(docs)
            maps[gp + "_days"] = docs.dates
            maps[gp + "_ptr"] = docs.patient
        refs, codes = unique(data)
        for gp, ix in zip(groups, codes, strict=True):
            maps[gp] = ix
        print("unique", key, len(refs), list(map(len, codes)), flush=True)
        lengths = []
        buf = folder / "text.partial"
        with buf.open("wb") as dest:
            for j in range(0, len(refs), 256):
                parts = [h.tokens[h.ptr[k] : h.ptr[k + 1]].tolist() for h, k in refs[j : j + 256]]
                texts = source.decode_batch(parts, skip_special_tokens=False)
                records = target.encode_batch_fast(texts, add_special_tokens=False)
                for r in records:
                    y = r.ids
                    lengths.append(len(y))
                    dest.write(np.asarray(y, dtype="<u4").tobytes())
                if j % 8192 == 0:
                    print(key, j, len(refs), round(time.monotonic() - step, 1), flush=True)
        if min(lengths) < 1 or max(lengths) > 32768:
            raise ValueError("invalid note length")
        dst = folder / "text.bin"
        buf.replace(dst)
        temp = file.with_suffix(".tmp")
        with temp.open("wb") as f:
            np.savez(
                f,
                patients=indices[i][1],
                offsets=np.r_[0, np.cumsum(lengths, dtype=np.int64)],
                vocabulary=token,
                base=sha,
                tokens=digest(dst),
                **maps,
            )
        temp.replace(file)
        print(
            "ready",
            key,
            len(lengths),
            sum(lengths),
            max(lengths),
            round(time.monotonic() - step, 1),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("indices", type=int, nargs="+", choices=range(6))
    p.add_argument("--out", type=Path, default=Path("lab/note_lm"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    build(p.parse_args())
