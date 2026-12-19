"""Compute patient moments of subword frequency and time without reading labels."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np

from oci.note_learning.records import Histories
from oci.note_learning.response import moments

from .raw_histories import read_tokenizer, split


def prepare(a):
    digest = hashlib.sha256((a.data / "tokenizer.json").read_bytes()).hexdigest()
    vocab = read_tokenizer(a.data / "tokenizer.json").get_vocab_size()
    start = time.monotonic()
    folder = a.out / a.group
    folder.mkdir(exist_ok=True, parents=True)
    items = split(a.root, a.group)
    indices = a.indices if a.indices else range(len(items))
    for i in indices:
        key, expected = items[i]
        file = folder / (key + ".npz")
        if file.exists():
            with np.load(file) as f:
                if str(f["vocabulary"]) != digest or str(f["group"]) != a.group:
                    raise ValueError("changed data")
                np.testing.assert_array_equal(f["rows"], expected)
            continue
        data, rows = Histories.load(a.data / a.group / key, digest, a.group)
        order = np.argsort(rows)
        positions = order[np.searchsorted(rows[order], expected)]
        np.testing.assert_array_equal(rows[positions], expected)
        X = moments(data, vocab)[positions]
        tmp = file.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, words=X, rows=expected, vocabulary=digest, group=a.group)
        tmp.replace(file)
        print(i, key, X.shape, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("indices", type=int, nargs="*")
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--out", type=Path, default=Path("lab/chart_tasks"))
    p.add_argument("--group", choices=["auxiliary", "develop", "indirect"], default="auxiliary")
    prepare(p.parse_args())
