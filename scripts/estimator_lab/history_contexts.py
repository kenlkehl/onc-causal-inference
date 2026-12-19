"""Create training studies with the exact representation a new study gets.

This uses auxiliary populations only. The split reserves the same people
for factual training responses across context sizes. No clinical fields or
trial responses are used in forming the patient representation.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning import inference
from oci.note_learning.records import Histories

from .chart_sequences import PRIMARY
from .confirm_models import digest
from .extra_views import encode
from .raw_histories import split

COUNTS = (1280, 3840)
QUERY = 1024


def select(root):
    """Keep auxiliary groups that can supply disjoint full contexts and queries."""
    return [
        (key, rows) for key, rows in split(root, "auxiliary") if len(rows) >= max(COUNTS) + QUERY
    ]


def partition(size, index, n):
    if n not in COUNTS or size < max(COUNTS) + QUERY:
        raise ValueError("need a full auxiliary population")
    x = np.random.default_rng([869731, index]).permutation(size)
    return x[:n], x[max(COUNTS) : max(COUNTS) + QUERY]


def run(a):
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.23)
    start = time.monotonic()
    if digest(a.model / "model.json") != PRIMARY:
        raise ValueError("unexpected learned history model")
    reader = inference.load(a.model, device=a.device).reader
    token = digest(a.model / "tokenizer.json")
    a.out.mkdir(parents=True, exist_ok=True)
    config = {
        "reader": PRIMARY,
        "code": {
            p.name: digest(p)
            for p in [Path(__file__), *sorted(Path(inference.__file__).parent.glob("*.py"))]
        },
    }
    for i, (key, rows) in enumerate(select(a.root)):
        src = a.data / "auxiliary" / key
        docs, people = Histories.load(src, token, "auxiliary")
        np.testing.assert_array_equal(people, rows)
        print(key, len(rows), round(time.monotonic() - start, 1), flush=True)
        setup = dict(
            config, metadata=digest(src / "records.npz"), tokens=digest(src / "tokens.bin")
        )
        for n in COUNTS:
            c, q = partition(len(rows), i, n)
            name = a.out / f"{key}_{n}.npz"
            ident = rows[np.r_[c, q]]
            check = name.with_suffix(".json")
            if name.is_file() and check.is_file():
                if json.loads(check.read_text()) != dict(setup, result=digest(name)):
                    raise ValueError("study setup has changed")
                with np.load(name) as data:
                    np.testing.assert_array_equal(data["rows"], ident)
                continue
            x = encode(reader, docs.subset(c), docs.subset(q))
            temp = name.with_suffix(".tmp")
            with temp.open("wb") as stream:
                np.savez(stream, rows=ident, x=x, n=n, reader=PRIMARY)
            temp.replace(name)
            check.write_text(json.dumps(dict(setup, result=digest(name)), sort_keys=True) + "\n")
            print(key, n, x.shape, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--model", type=Path, default=Path("research_models/learned_history"))
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--device", default="cuda")
    run(p.parse_args())
