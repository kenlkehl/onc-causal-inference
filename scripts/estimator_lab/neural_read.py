"""Extract learned patient measurements without treatment or outcome data."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.neural import Reader
from oci.note_learning.reader import NeuralReader, read_vectors
from oci.note_learning.records import Histories

from .raw_histories import split


def run(a):
    root = a.data
    file = a.model
    if a.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(a.memory)
    torch.set_num_threads(1)
    active = NeuralReader.load(file, root / "tokenizer.json", device=a.device)
    reader = active.reader
    sha = hashlib.sha256(file.read_bytes()).hexdigest()
    if a.random is not None:
        torch.manual_seed(a.random)
        reader = Reader(reader.config).to(a.device).eval()
        sha = "untrained-" + str(a.random) + "-" + sha
    for group in a.groups:
        folders = split(a.root, group)
        dest = a.out / group
        dest.mkdir(exist_ok=True, parents=True)
        for i in a.indices:
            start = time.monotonic()
            key, targets = folders[i]
            path = dest / (key + ".npz")
            if path.exists():
                with np.load(path) as f:
                    if (
                        str(f["model"]) != sha
                        or bool(f["bf16"]) != a.bf16
                        or ("values" in f.files) != a.notes
                    ):
                        raise ValueError("different precomputation")
                    np.testing.assert_array_equal(f["rows"], targets)
                continue
            histories, rows = Histories.load(root / group / key, active.digest, group)
            # Align whole, contiguous histories before encoding them.
            pos = np.argsort(rows)
            ix = pos[np.searchsorted(rows[pos], targets)]
            np.testing.assert_array_equal(rows[ix], targets)
            print("read", i, key, histories.n, len(histories.tokens), flush=True)
            values = read_vectors(reader, histories, batch=a.batch, bf16=a.bf16, per_note=a.notes)
            for k in ("pooled", "projected"):
                values[k] = values[k][ix]
            if a.notes:
                original = values.pop("patients")
                docs = np.concatenate([np.arange(original[j], original[j + 1]) for j in ix])
                for k in ("logits", "values", "days"):
                    values[k] = values[k][docs]
                values["patients"] = np.r_[0, np.diff(original)[ix].cumsum()]
            tmp = path.with_suffix(".partial")
            with tmp.open("wb") as f:
                np.savez(f, **values, model=sha, rows=targets, bf16=a.bf16, group=group)
            tmp.replace(path)
            elapsed = time.monotonic() - start
            print(
                "done",
                i,
                group,
                key,
                round(elapsed, 1),
                round(len(histories.tokens) / elapsed / 1.0e3, 1),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int, choices=range(6))
    p.add_argument(
        "--groups", nargs="+", choices=["develop", "indirect"], default=["develop", "indirect"]
    )
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--notes", action="store_true")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--random", type=int)
    p.add_argument("--memory", type=float, default=0.24)
    p.add_argument("--batch", type=int, default=512)
    run(p.parse_args())
