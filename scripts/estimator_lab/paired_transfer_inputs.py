"""Prepare outcome-free PFN heads on the existing transfer patients."""

import argparse
import copy
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from oci.representation_lab import readers, streams

from . import (
    paired_numbers,
    pfn_read,
    transport_curves,
    transport_numbers,
    transport_records,
)
from .confirm_models import digest
from .extra_panel import put
from .raw_histories import split

KEYS = ("pfn", "masked")


def models(a):
    other = copy.copy(a)
    other.out = a.paired
    other.pairs = other.out / "reconstruct.npz"
    out = {}
    source = None
    for key in KEYS:
        path = other.out / key / "best.pt"
        net, info = paired_numbers.checked(other, path)
        if source is not None and info != source:
            raise ValueError("mismatched training")
        source = info
        out[key] = (net, digest(path))
    return out, source


def fingerprints(a):
    return {
        "training": {key: digest(a.paired / key / "best.pt") for key in KEYS},
        "tasks": digest(a.paired / "targets.npz"),
        "source": digest(a.paired / "reconstruct.npz"),
        "code": {
            v.name: digest(v)
            for v in [
                Path(__file__),
                *[
                    Path(x.__file__)
                    for x in (
                        paired_numbers,
                        pfn_read,
                        streams,
                        readers,
                        transport_numbers,
                    )
                ],
            ]
        },
    }


def read(path, rows):
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != {"rows", *KEYS}:
            raise ValueError("incorrect feature set")
        np.testing.assert_array_equal(f["rows"], rows)
        values = {key: f[key] for key in KEYS}
    if any(
        v.shape != (len(rows), paired_numbers.WIDTH) or not np.isfinite(v).all()
        for v in values.values()
    ):
        raise ValueError("invalid summaries")
    return values


def checked(a, i, site):
    path = a.out / "features" / f"{i}.npz"
    _, old = transport_curves.checked(a.source / "features", i, site, a.home)
    identity = {
        "site": site.profile(),
        "prior": old["payload"],
        "input": old["input"],
        "implementation": fingerprints(a),
        "output": digest(path),
    }
    if json.loads(path.with_suffix(".json").read_text()) != identity:
        raise ValueError("changed notes, reader or summaries")
    return read(path, site.rows), identity


def prepare(a):
    torch.set_num_threads(1)
    if a.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.14)
    groups = transport_records.populations(a.root)
    auxiliary = np.concatenate([ids for _, ids in split(a.root, "auxiliary")])
    selected, common = models(a)
    token = fingerprints(a)
    if token["training"] != {k: v[1] for k, v in selected.items()}:
        raise ValueError("changed weights")
    (a.out / "features").mkdir(parents=True, exist_ok=True)
    start = monotonic()
    for i in a.indices:
        site = groups[i]
        path = a.out / "features" / f"{i}.npz"
        meta = path.with_suffix(".json")
        if not meta.exists():
            cache, info = transport_numbers.inputs(a, i, site.rows)
            _, old = transport_curves.checked(a.source / "features", i, site, a.home)
            transport_numbers.check_spec(info, common["records"], auxiliary, site.rows)
            if old["input"] != info:
                raise ValueError("changed text")
            store = streams.Store.concatenate(
                list(streams.read_shards(cache, site.rows, "transport", block=64))
            )
            np.testing.assert_array_equal(store.rows, site.rows)
            values = {}
            for key, (net, _) in selected.items():
                states = pfn_read.extract(net, store, site.rows, 48, a.device)
                values[key] = paired_numbers.head(net, states)
                print(i, key, len(states), round(monotonic() - start, 1), flush=True)
            del store
            temp = path.with_suffix(".partial")
            with temp.open("wb") as f:
                np.savez(f, rows=site.rows, **values)
            read(temp, site.rows)
            temp.replace(path)
            put(
                meta,
                {
                    "site": site.profile(),
                    "prior": old["payload"],
                    "input": info,
                    "implementation": token,
                    "output": digest(path),
                },
            )
        checked(a, i, site)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--paired", type=Path, default=Path("lab/reader_work/paired_numbers")
    )
    p.add_argument("--home", type=Path, default=Path("lab/transport"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument(
        "--source", type=Path, default=Path("lab/reader_work/transport_paths")
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument(
        "--indices", nargs="+", type=int, choices=range(6), default=list(range(6))
    )
    prepare(p.parse_args())
