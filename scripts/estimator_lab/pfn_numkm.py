"""Local NumKM measurements from TinyOncBERT. No outcome data used here."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.representation_lab.streams import Store, read_shards

from .confirm_models import digest
from .raw_histories import split


def align(available, wanted):
    if (
        available.shape != wanted.shape
        or len(np.unique(wanted)) != len(wanted)
        or not np.array_equal(np.sort(available), np.sort(wanted))
    ):
        raise ValueError("need a permutation of the same patients")
    loc = np.argsort(available)
    return loc[np.searchsorted(available[loc], wanted)]


def matrix(store, rows, n, device, *, k=128):
    order = align(store.rows, rows)
    x = store.num_km(order[:n], order[n:], device=device, k=k)
    for block in (x[:n], x[n:]):
        if np.isinf(block).any():
            raise ValueError("infinite reading")
    return x


def exact_panel(a, cohort, expected):
    raw = a.raw / a.group / cohort
    with np.load(raw / "records.npz", allow_pickle=False) as f:
        ids = f["patients"]
        align(ids, expected)
        if str(f["split"]) != a.group:
            raise ValueError("unexpected domain")
    folder = a.cache / a.group / cohort
    store = Store.concatenate(list(read_shards(folder, ids, a.group, block=a.block)))
    path = folder / "000000.npz"
    with np.load(path, allow_pickle=False) as f:
        source = json.loads(str(f["identity"]))
    if source["notes"] != digest(raw / "records.npz") or source["tokens"] != digest(
        raw / "tokens.bin"
    ):
        raise ValueError("raw notes differ from input to chunking")
    return store, source


def report(store, matrix, n):
    keep, total = store.counts.T
    present = np.isfinite(matrix[:n])
    return {
        "people": len(keep),
        "notes": len(store.days),
        "mentions": len(store.values),
        "units": int(total.sum()),
        "kept": int(keep.sum()),
        "affected": int((total != keep).sum()),
        "fraction": float(keep.sum() / max(1, total.sum())),
        "observed": float(present.mean()),
        "coverage": np.quantile(present.mean(0), [0, 0.25, 0.5, 0.75, 1]).tolist(),
    }


def run(a):
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.19)
    start = time.monotonic()
    groups = split(a.root, a.group)
    a.out.mkdir(parents=True, exist_ok=True)
    for i in a.indices:
        name, rows = groups[i]
        target = a.out / (name + ".npz")
        store, spec = exact_panel(a, name, rows)
        n = 4096
        if len(rows) != n + 512:
            raise ValueError("mismatched development partition")
        x = matrix(store, rows, n, a.device)
        profile = report(store, x, n)
        if target.exists():
            with np.load(target, allow_pickle=False) as f:
                np.testing.assert_array_equal(f["rows"], rows)
                np.testing.assert_allclose(
                    f["numkm"], x, atol=1e-4, rtol=1e-5, equal_nan=True
                )
        else:
            temp = target.with_suffix(".tmp")
            with temp.open("wb") as f:
                np.savez(
                    f,
                    rows=rows,
                    group=a.group,
                    numkm=x,
                    profile=json.dumps(profile, sort_keys=True),
                    source=json.dumps(spec, sort_keys=True),
                )
            temp.replace(target)
        del store
        print(name, profile, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("indices", type=int, nargs="+", choices=range(6))
    parser.add_argument("--block", type=int, default=64)
    parser.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    parser.add_argument("--raw", type=Path, default=Path("lab/raw_notes"))
    parser.add_argument("--group", choices=["develop", "indirect"], default="develop")
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args())
