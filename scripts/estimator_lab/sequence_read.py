"""Apply a frozen clinical sequence encoder. No response files or feature names required."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.full_text import Architecture, FullReader, SequenceStore
from oci.note_learning.records import Histories

from .raw_histories import split


def run(a):
    torch.set_num_threads(1)
    weights = torch.load(a.model, map_location="cpu", weights_only=True)
    model = FullReader(Architecture(**weights["config"]))
    model.load_state_dict(weights["reader"], strict=True)
    model.to(a.device).eval()
    digest = hashlib.sha256((a.data / "tokenizer.json").read_bytes()).hexdigest()
    if digest != weights["tokenizer"]:
        raise ValueError("frozen vocabulary mismatch")
    ident = hashlib.sha256(a.model.read_bytes()).hexdigest()
    start = time.monotonic()
    for group in a.groups:
        cohorts = split(a.root, group)
        folder = a.out / group
        folder.mkdir(exist_ok=True, parents=True)
        for i in a.indices:
            name, rows = cohorts[i]
            file = folder / (name + ".npz")
            if file.exists():
                with np.load(file) as f:
                    if (
                        str(f["model"]) != ident
                        or bool(f["bf16"]) != a.bf16
                        or str(f["group"]) != group
                    ):
                        raise ValueError("changed features")
                    np.testing.assert_array_equal(rows, f["rows"])
                continue
            records, ids = Histories.load(a.data / group / name, digest, group)
            order = np.argsort(ids)
            ix = order[np.searchsorted(ids[order], rows)]
            np.testing.assert_array_equal(rows, ids[ix])
            data = SequenceStore(
                records, model.config.vocab, device=a.device, cache=a.device.startswith("cuda")
            )
            z = model.predict(data, rows=ix, limit=a.limit, bf16=a.bf16, patients=48)
            if not np.isfinite(z).all():
                raise ValueError("non-finite features")
            tmp = file.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez(f, learned_sequence=z, model=ident, group=group, rows=rows, bf16=a.bf16)
            tmp.replace(file)
            print(name, group, z.shape, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int, choices=range(6))
    p.add_argument("--device", default="cuda")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--limit", type=int, default=4096)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    p.add_argument(
        "--groups", nargs="+", choices=["develop", "indirect"], default=["develop", "indirect"]
    )
    run(p.parse_args())
