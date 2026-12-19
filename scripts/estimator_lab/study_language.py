"""Build local, outcome-free populations for learned similarity."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np

from oci.note_learning.measurement import prepare
from oci.note_learning.records import Histories

from .raw_histories import read_tokenizer, split


def select(a, group, i):
    key, rows = split(a.root, group)[i]
    if group == "auxiliary":
        gen = np.random.default_rng([51392, i])
        rows = gen.permutation(rows)[: a.limit]
        n = len(rows)
    else:
        if len(rows) != 4608:
            raise ValueError("unexpected population")
        n = 4096
    return key, rows, n


def build(a, group, i, sha, size):
    key, rows, n = select(a, group, i)
    out = a.out / group
    out.mkdir(exist_ok=True, parents=True)
    path = out / (key + ".npz")
    start = time.monotonic()
    if path.exists():
        with np.load(path) as f:
            if str(f["sha"]) != sha or str(f["group"]) != group or int(f["n"]) != n:
                raise ValueError("changed settings")
            np.testing.assert_array_equal(rows, f["ids"])
            return
    docs, ids = Histories.load(a.data / group / key, sha, group)
    order = np.argsort(ids)
    loc = order[np.searchsorted(ids[order], rows)]
    np.testing.assert_array_equal(ids[loc], rows)
    print("input", key, len(rows), n, flush=True)
    parts, values = prepare(docs.subset(loc), n, size)
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez(f, sha=sha, group=group, n=n, vocab=size, ids=rows, units=parts, values=values)
    tmp.replace(path)
    print("done", key, values.shape, round(time.monotonic() - start, 1), flush=True)


def run(a):
    if a.limit < 128:
        raise ValueError("need larger context")
    vocab = a.data / "tokenizer.json"
    sha = hashlib.sha256(vocab.read_bytes()).hexdigest()
    size = read_tokenizer(vocab).get_vocab_size()
    for group in a.groups:
        sequence = a.indices if a.indices else list(range(len(split(a.root, group))))
        if not 0 <= min(sequence) <= max(sequence) < len(split(a.root, group)):
            raise ValueError("invalid population indices")
        for i in sequence:
            build(a, group, i, sha, size)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("indices", nargs="*", type=int)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--out", type=Path, default=Path("lab/similarity"))
    p.add_argument(
        "--groups", nargs="+", choices=["auxiliary", "develop", "indirect"], default=["auxiliary"]
    )
    p.add_argument("--limit", type=int, default=4096)
    run(p.parse_args())
