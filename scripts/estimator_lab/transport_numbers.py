"""Read historical text in the six external-cohort exercises.

No trial definitions, simulated measurements or patient outcomes enter the
reader. Only pretreatment note tokens, patient indices and frozen readers.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.directions import Projection
from oci.representation_lab.streams import Store, read_shards

from . import pfn_read, transport_records
from .confirm_models import digest
from .extra_panel import put
from .raw_histories import split

# Each tuple fixes an orientation computed in independent auxiliary studies.
INPUTS = {
    "amounts": ("pfn", "width80", 0.20),
    "matched": ("pfn", "width15", 0.15),
    "masked": ("masked", "width15", 0.15),
}


def check_spec(record, source, fitting, rows):
    tags = ["block", "codec", "encoder", "vocab", "code"]
    if record["group"] != "transport" or set(record).difference(tags) != {
        "group",
        "notes",
        "tokens",
    }:
        raise ValueError("wrong input domain")
    if not source or any(
        any(meta[t] != record[t] for t in tags) or meta["group"] != "auxiliary"
        for meta in source.values()
    ):
        raise ValueError("changed note embedding")
    if len(rows) != len(np.unique(rows)) or np.intersect1d(fitting, rows).size:
        raise ValueError("overlapping patients")


def reader(a, kind):
    where = a.readers / kind
    data = where / "best.pt"
    label = digest(data)
    model, meta = pfn_read.checkpoint(data, a.device)
    if model.cfg.kind != kind or meta["stride"] != 4:
        raise ValueError("wrong reader or historical set")
    ps, info = {}, {}
    for method, (encoder, variant, penalty) in INPUTS.items():
        if kind != encoder:
            continue
        folder = a.readers / variant / kind
        path = folder / "basis.npz"
        entry = json.loads((folder / "basis.json").read_text())
        fit = entry["fit"]
        if (
            digest(path) != entry["digest"]
            or fit["model"] != label
            or fit["features"] != digest(where / "projection/shared.npz")
            or fit["penalty"] != penalty
            or fit["rank"] != 80
            or fit["kind"] != kind
            or fit["observations"] == meta["trials"]
        ):
            raise ValueError("invalid direction map")
        ps[method] = Projection.load(path, label)
        info[method] = entry
    return model, meta["records"], ps, info


def inputs(a, i, rows):
    folder = a.home / "data" / str(i)
    cache = a.cache / "transport" / str(i)
    with np.load(folder / "records.npz") as f:
        if str(f["split"]) != "transport":
            raise ValueError("unexpected sample")
        np.testing.assert_array_equal(f["patients"], rows)
    with np.load(cache / "000000.npz") as f:
        meta = json.loads(str(f["identity"]))
    if (
        digest(folder / "records.npz") != meta["notes"]
        or digest(folder / "tokens.bin") != meta["tokens"]
    ):
        raise ValueError("different chart")
    return cache, meta


def arrays(path, rows):
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != set(INPUTS) | {"rows"}:
            raise ValueError("unexpected columns")
        np.testing.assert_array_equal(f["rows"], rows)
        out = {k: f[k] for k in INPUTS}
    if any(
        v.shape != (len(rows), 80) or not np.isfinite(v).all() for v in out.values()
    ):
        raise ValueError("invalid representation")
    return out


def run(a):
    start = time.monotonic()
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.28)
    options = {k: reader(a, k) for k in ("pfn", "masked")}
    auxiliary = np.concatenate([ids for _, ids in split(a.root, "auxiliary")])
    groups = transport_records.populations(a.root)
    a.out.mkdir(parents=True, exist_ok=True)
    for i in a.indices:
        s = groups[i]
        cache, meta = inputs(a, i, s.rows)
        for _, sources, _, _ in options.values():
            check_spec(meta, sources, auxiliary, s.rows)
        dest = a.out / f"{i}.npz"
        marker = dest.with_suffix(".json")
        identity = {
            "profile": s.profile(),
            "input": meta,
            "models": {k: data[3] for k, data in options.items()},
            "code": {
                p.name: digest(p) for p in (Path(__file__), Path(pfn_read.__file__))
            },
        }
        if marker.exists():
            if json.loads(marker.read_text()) != {**identity, "data": digest(dest)}:
                raise ValueError("changed export")
            arrays(dest, s.rows)
            continue
        store = Store.concatenate(
            list(read_shards(cache, s.rows, "transport", block=64))
        )
        out = {}
        for kind, (model, _, ps, _) in options.items():
            x = pfn_read.extract(model, store, s.rows, a.batch, a.device)
            for name, projection in ps.items():
                out[name] = projection.transform(x).astype(np.float32)
            print(i, kind, len(x), round(time.monotonic() - start, 2), flush=True)
        del store
        tmp = dest.with_suffix(".partial")
        with tmp.open("wb") as f:
            np.savez(f, rows=s.rows, **out)
        arrays(tmp, s.rows)
        tmp.replace(dest)
        put(marker, {**identity, "data": digest(dest)})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+", choices=range(6))
    p.add_argument("--home", type=Path, default=Path("lab/transport"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--readers", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default="cuda")
    run(p.parse_args())
