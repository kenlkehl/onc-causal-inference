"""Context-only word choices and visit patterns from pre-index notes."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.records import Histories
from oci.representation_lab import lexical_choice

from .confirm_models import digest
from .pfn_numkm import align
from .raw_histories import read_tokenizer, split
from .reader_features import save
from .reader_holdout import CONTEXT


def clock(path, rows):
    # Restrict imports from this archive to the unsupervised 12-topic fit
    # and the event times. It also contains unrelated trial-trained features.
    with np.load(path, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["rows"], rows)
        result = f["visits"]
    if result.shape != (len(rows), 52) or np.isinf(result).any():
        raise ValueError("inconsistent visit representation")
    return result


def run(a):
    start = time.monotonic()
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.20)
    token = a.data / "tokenizer.json"
    fingerprint = digest(token)
    vocab = read_tokenizer(token).get_vocab_size()
    for i, (key, rows) in enumerate(split(a.root, "develop")):
        if i not in a.indices:
            continue
        src = a.data / "develop" / key
        notes, ids = Histories.load(src, fingerprint, "develop")
        order = align(ids, rows)
        np.testing.assert_array_equal(ids[order], rows)
        notes = notes.subset(order)
        context = a.topics / (key + ".npz")
        matrices, book = lexical_choice.encode(notes, CONTEXT, vocab, device=a.device)
        matrices["view_clock"] = clock(context, rows)
        meta = {
            "tokenizer": fingerprint,
            "pairs": len(book.topics),
            "fills": book.choices.shape[1],
            "notes": digest(src / "tokens.bin"),
            "dates": digest(src / "records.npz"),
            "visits": digest(context),
            "source": digest(Path(lexical_choice.__file__)),
            "program": digest(Path(__file__)),
        }
        save(a.out / "values/develop" / (key + ".npz"), meta, rows, "develop", matrices)
        print(
            key,
            len(rows),
            len(book.topics),
            np.round(np.quantile(book.coverage, [0.1, 0.5, 0.9]), 3),
            round(time.monotonic() - start, 1),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int, choices=range(6))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--topics", type=Path, default=Path("lab/clean"))
    p.add_argument("--device", default="cuda")
    run(p.parse_args())
