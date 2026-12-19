"""Tokenize dated notes for self-supervision. Only identifiers, days and text.

The writer-instruction intervention is applied before either reader. It is
solely a development stress test and is unavailable during pretraining.
"""

from __future__ import annotations

import argparse
import json
import time
from hashlib import sha256
from itertools import islice
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from oci.note_learning.reader import vocabulary as read_tokenizer

from .coverage import remove_summary
from .discovery_inputs import selection
from .history import DEVELOP, cohorts
from .text_inputs import read_records


def tokenizer(docs, size=16384):
    if not 512 <= size <= 65535:
        raise ValueError("invalid vocabulary size")
    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    # Reserve 0 for padding, 1 for masking. Actual bytes are always present.
    trainer = trainers.BpeTrainer(
        vocab_size=size,
        min_frequency=3,
        show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["<pad>", "<mask>"],
    )
    t.train_from_iterator(docs, trainer=trainer)
    # Raw documents can themselves contain the strings <pad> and <mask>.
    # Force these to remain normal byte sequences when encoding.
    t.encode_special_tokens = True
    return t


def split(root, group):
    m, idx, keep, others = cohorts(root)
    if group == "auxiliary":
        x = [(m["cohorts"][j]["cohort"], np.flatnonzero(idx == j)) for j in np.unique(idx[keep])]
    elif group in ("develop", "indirect"):
        x = [(k, selection(others[k], i)) for i, k in enumerate(DEVELOP)]
    else:
        raise ValueError("only auxiliary training and development sets are available")
    return x


def histories(a, key, ids, rows):
    if a.group == "indirect":
        from .residual_notes import phrases, scrub

        terms = phrases(
            json.loads((a.design / key / "cohort.json").read_text())["disease_features"]
        )
    for j, notes in read_records(a.corpus, key, ids, rows):
        # Supply the same histories as in the preceding ablation. The
        # encoder itself only tokenizes and accepts the acquisition dates.
        if a.group == "indirect":
            xs = scrub(notes, terms)[0]
        else:
            xs = remove_summary(notes)
        yield j, xs


def docs(a, groups, ids):
    for key, rows in groups:
        for _, items in islice(histories(a, key, ids, rows), 32):
            yield from (r["text"] for r in items)


def build(a, td, path, key, rows, ids):
    dest = path / key
    file = dest / "records.npz"
    if file.exists():
        with np.load(file) as x:
            if str(x["sha"]) != td or not np.array_equal(np.sort(x["patients"]), np.sort(rows)):
                raise ValueError("changed inputs")
        return
    t = read_tokenizer(a.out / "tokenizer.json")
    dest.mkdir(exist_ok=True, parents=True)
    tmp = dest / "pieces.partial"
    dt = []
    lengths = []
    patients = []
    counts = []
    start = time.perf_counter()
    buf = []

    def emit(f):
        if not buf:
            return
        for encoded in t.encode_batch_fast(buf, add_special_tokens=False):
            items = encoded.ids
            if not len(items) or min(items) < 2:
                raise ValueError("empty note or control token in text")
            lengths.append(len(items))
            f.write(np.asarray(items, dtype="<u2").tobytes())
        buf.clear()

    with tmp.open("wb") as f:
        for j, items in histories(a, key, ids, rows):
            if not items:
                raise ValueError("no documents")
            patients.append(j)
            counts.append(len(items))
            for item in items:
                dt.append(item["day_from_index"])
                buf.append(item["text"])
                if len(buf) >= 128:
                    emit(f)
            if len(patients) % 400 == 0:
                print(
                    key,
                    len(patients),
                    len(rows),
                    round(sum(lengths) / 1.0e6, 2),
                    round(time.perf_counter() - start, 1),
                    flush=True,
                )
        emit(f)
    if not np.array_equal(np.sort(patients), np.sort(rows)) or len(lengths) != len(dt):
        raise ValueError("index mismatch")
    days = np.asarray(dt, dtype=np.float32)
    if not np.isfinite(days).all() or np.max(days) > 0:
        raise ValueError("invalid day")
    if tmp.stat().st_size != 2 * sum(lengths):
        raise ValueError("incomplete cache")
    tmp.replace(dest / "tokens.bin")
    tmp = dest / "records.partial"
    with tmp.open("wb") as f:
        np.savez(
            f,
            days=days,
            patients=np.array(patients, np.int64),
            notes=np.r_[0, np.cumsum(counts, dtype=np.int64)],
            tokens=np.r_[0, np.cumsum(lengths, dtype=np.int64)],
            sha=td,
            split=a.group,
        )
    tmp.replace(file)
    print(
        "done",
        key,
        len(rows),
        len(dt),
        sum(lengths),
        round(time.perf_counter() - start, 1),
        flush=True,
    )


def main(a):
    groups = split(a.root, a.group)
    ids = json.loads((a.root / "train/patient_ids.json").read_text())
    a.out.mkdir(exist_ok=True, parents=True)
    vocab = a.out / "tokenizer.json"
    if a.learn:
        if a.group != "auxiliary" or vocab.exists():
            raise ValueError("need a new vocabulary fitted to auxiliary records")
        t = tokenizer(docs(a, groups, ids))
        t.save(str(vocab))
        print(t.get_vocab_size(), sha256(vocab.read_bytes()).hexdigest(), flush=True)
        return
    if a.parts < 1 or not 0 <= a.part < a.parts:
        raise ValueError("invalid partition")
    td = sha256(vocab.read_bytes()).hexdigest()
    for key, rows in groups[a.part :: a.parts]:
        build(a, td, a.out / a.group, key, rows, ids)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", type=int, nargs="?", default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--corpus", type=Path, default=Path("lab/text"))
    p.add_argument("--out", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--design", type=Path)
    p.add_argument("--group", choices=["auxiliary", "develop", "indirect"], default="auxiliary")
    p.add_argument("--learn", action="store_true")
    main(p.parse_args())
