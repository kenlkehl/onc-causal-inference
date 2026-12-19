"""Fit unsupervised patient directions in the context's dated note vectors."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.distribution import Axes, Distribution
from oci.note_learning.events import EventStore, Observations

from .confirm_models import digest
from .raw_histories import split


def pretrained(folder, key, g, rows):
    folder = folder / key
    meta = json.loads((folder / "progress.json").read_text())
    f = folder / "input.npz"
    weights = folder / "frozen.npy"
    if (
        not meta.get("complete")
        or digest(f) != meta["settings"]["inputs"]
        or digest(weights) != meta["output"]
    ):
        raise ValueError("incomplete or changed input")
    x = np.load(weights, mmap_mode="r")
    with np.load(f) as data:
        np.testing.assert_array_equal(rows, data["patients"])
        notes = data[g]
        ptr = data[g + "_ptr"]
        days = data[g + "_days"]
        for j in range(2):
            yield Observations(x[notes, j, :], days, ptr)


def learned(folder, key, g, rows):
    with np.load(folder / g / (key + ".npz"), allow_pickle=False) as f:
        np.testing.assert_array_equal(rows, f["rows"])
        if str(f["group"]) != g:
            raise ValueError("text group mismatch")
        yield Observations(f["X"], f["days"], f["ptr"])


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.25)
    n = 4096
    mode = learned if a.events else pretrained
    for g in a.groups:
        items = split(a.root, g)
        for i in a.indices:
            key, rows = items[i]
            name = key + ".npz"
            out = a.out / g / name
            out.parent.mkdir(exist_ok=True, parents=True)
            parts = []
            for records in mode(a.input, key, g, rows):
                store = EventStore(records, device)
                space = Distribution.fit(store, n, rank=a.dim, k=a.clusters)
                parts.append(space.transform(store))
                del records, space, store
            avg, residual, slope, tempo = [torch.cat(z, 1) for z in zip(*parts, strict=True)]

            def fit(x, rank):
                return Axes.fit(x[:n], rank).apply(x).cpu().numpy()

            full = fit(avg, 128)
            local = fit(residual, 128)
            time = fit(torch.cat([residual, slope, tempo], 1), 128)
            compact = fit(torch.cat([avg, residual, slope, tempo], 1), 64)
            with np.load(a.shared / g / name) as f:
                np.testing.assert_array_equal(rows, f["rows"])
                if str(f["group"]) != g:
                    raise ValueError("wrong shared inputs")
                x = f["learned_basis"]
            with np.load(a.local / g / name) as f:
                np.testing.assert_array_equal(rows, f["rows"])
                if str(f["group"]) != g:
                    raise ValueError("wrong local inputs")
                z = f["learned_local"]
            arrays = {
                "learned_average": full,
                "learned_residual": local,
                "learned_time": time,
                "learned_fusion": np.column_stack([x, compact]),
                "learned_extended": np.column_stack([x, z, compact]),
            }
            model = hashlib.sha256()
            for k, v in arrays.items():
                if not np.isfinite(v).all():
                    raise ValueError("invalid embedding")
                model.update(k.encode() + v.tobytes())
            marker = model.hexdigest()
            if out.exists():
                with np.load(out) as f:
                    np.testing.assert_array_equal(rows, f["rows"])
                    if str(f["model"]) != marker:
                        raise ValueError("different result or floating point settings")
                continue
            tmp = out.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez(f, rows=rows, group=g, model=marker, **arrays)
            tmp.replace(out)
            print(key, g, "source", mode.__name__, full.shape, compact.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+", choices=range(6))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--events", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dim", type=int, default=96)
    p.add_argument("--clusters", type=int, default=16)
    p.add_argument(
        "--groups", nargs="+", choices=["develop", "indirect"], default=["develop", "indirect"]
    )
    p.add_argument("--shared", type=Path, default=Path("lab/neural/axesrelative/values"))
    p.add_argument("--local", type=Path, default=Path("lab/neural/p2additive/values"))
    run(p.parse_args())
