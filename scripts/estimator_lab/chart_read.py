"""Read histories with a frozen encoder. This entrypoint never opens trial outcomes."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.response import HistoryEncoder, Shape

from .raw_histories import split


def run(a):
    torch.set_num_threads(1)
    weights = torch.load(a.model, weights_only=True, map_location="cpu")
    reader = HistoryEncoder(Shape(**weights["config"]))
    reader.load_state_dict(weights["reader"], strict=True)
    reader.to(a.device).eval()
    sha = hashlib.sha256(a.model.read_bytes()).hexdigest()
    for group in a.groups:
        folder = a.out / group
        folder.mkdir(exist_ok=True, parents=True)
        samples = split(a.root, group)
        if any(k < 0 or k >= len(samples) for k in a.indices):
            raise ValueError("invalid index for this population")
        for i in a.indices:
            key, order = samples[i]
            dest = folder / (key + ".npz")
            if dest.exists():
                with np.load(dest, allow_pickle=False) as f:
                    np.testing.assert_array_equal(f["rows"], order)
                    if str(f["model"]) != sha or str(f["group"]) != group:
                        raise ValueError("unmatched frozen model")
                continue
            with np.load(a.data / group / (key + ".npz"), allow_pickle=False) as f:
                if str(f["vocabulary"]) != weights["tokenizer"] or str(f["group"]) != group:
                    raise ValueError("wrong features")
                np.testing.assert_array_equal(f["rows"], order)
                z = reader.predict(f["words"])
            tmp = dest.with_suffix(".tmp")
            with tmp.open("wb") as handle:
                np.savez(handle, rows=order, learned_response=z, model=sha, group=group)
            tmp.replace(dest)
            print(i, group, key, weights["epoch"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+", choices=range(21))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--data", type=Path, default=Path("lab/chart_tasks"))
    p.add_argument(
        "--groups",
        nargs="+",
        choices=["develop", "indirect", "auxiliary"],
        default=["develop", "indirect"],
    )
    p.add_argument("--device", default="cpu")
    run(p.parse_args())
