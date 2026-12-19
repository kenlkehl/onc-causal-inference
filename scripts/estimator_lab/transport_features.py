"""Export transferable features with no assignments, responses or target variables."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning import inference
from oci.trajectory_learning import encoder
from oci.trajectory_learning import inference as trajectories
from oci.trajectory_learning.panel import Store

from . import extra_views, transport_records
from .confirm_models import digest

SHA = {
    "compact": "0e6df58eedc4e9ae72459f8945466d3f94b308990a03326c5d85a49a4eb43fdf",
    "large": "e1239a94320b12ca3fd355283995d3b5d68a2918228122a38071e2d52912e2ca",
    "numeric": "34016ed3f1aa380b9bd99a3cb3a3a97ad8c2b4e5bafa27a491a31658f3cb25e9",
}
NAMES = {
    "compact": "learned_history",
    "large": "learned_history_large",
    "numeric": "learned_series",
}
WIDTH = {"compact": 128, "large": 144, "numeric": 64}


def identity():
    root = Path(__file__).resolve().parents[2]
    sources = [
        Path(p).resolve()
        for p in [
            __file__,
            extra_views.__file__,
            transport_records.__file__,
            *sorted(Path(inference.__file__).parent.glob("*.py")),
            *sorted(Path(trajectories.__file__).parent.glob("*.py")),
        ]
    ]
    return {"readers": SHA, "code": {str(p.relative_to(root)): digest(p) for p in sources}}


def encode_numeric(model, series):
    """Packed equivalent of Reader.read, with the same missing-record convention."""
    device = next(model.net.parameters()).device
    known = set(model.scale.keys)
    keep = np.array([k in known for k in series.keys], dtype=bool)[series.channel]
    present = np.bincount(series.row[keep], minlength=series.n) > 0
    with torch.autocast(device.type, enabled=False):
        x = encoder.read(model.net, Store([series], model.scale, device))
    z = model.projection.transform(x)
    z[~present] = np.nan
    return z


def verify(path, split, source, version):
    doc = json.loads(path.with_suffix(".json").read_text())
    if doc != {
        "profile": split.profile(),
        "source": source,
        "models": version,
        "data": digest(path),
    }:
        raise ValueError("different inputs")
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != set(WIDTH) | {"rows"}:
            raise ValueError("only measurement columns allowed")
        np.testing.assert_array_equal(f["rows"], split.rows)
        features = {k: f[k] for k in WIDTH}
    for k, x in features.items():
        if x.shape != (len(split.rows), WIDTH[k]) or not np.isfinite(x).all():
            raise ValueError("unexpected or incomplete representation")
    np.testing.assert_array_equal(features["compact"][:, -64:], features["large"][:, -64:])
    return features, doc


def run(a):
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.28)
    started = time.monotonic()
    readers = {}
    spec = identity()
    sha = digest(a.models / NAMES["compact"] / "tokenizer.json")
    for kind, directory in NAMES.items():
        path = a.models / directory
        if digest(path / "model.json") != SHA[kind]:
            raise ValueError("unexpected reader")
        if kind == "numeric":
            readers[kind] = trajectories.load(path, device=a.device)
        else:
            if digest(path / "tokenizer.json") != sha:
                raise ValueError("unequal vocabulary")
            readers[kind] = inference.load(path, device=a.device).reader
    a.out.mkdir(exist_ok=True, parents=True)
    groups = transport_records.populations(a.root)
    for i in a.indices:
        split = groups[i]
        base = a.histories / str(i)
        src = digest(base / "source.json")
        path = a.out / f"{i}.npz"
        marker = path.with_suffix(".json")
        if marker.exists():
            verify(path, split, src, spec)
            continue
        docs, series = transport_records.load(base, split, sha)
        context = docs.subset(np.arange(split.n))
        query = docs.subset(np.arange(split.n, len(split.rows)))
        values = {}
        for name, reader in readers.items():
            if name == "numeric":
                values[name] = encode_numeric(reader, series)
            else:
                values[name] = extra_views.encode(reader, context, query)
            print(i, name, values[name].shape, round(time.monotonic() - started, 1), flush=True)
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as f:
            np.savez(f, rows=split.rows, **values)
        tmp.replace(path)
        marker.write_text(
            json.dumps(
                {"profile": split.profile(), "source": src, "models": spec, "data": digest(path)},
                sort_keys=True,
                indent=2,
            )
            + "\n"
        )
        verify(path, split, src, spec)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("indices", type=int, nargs="+", choices=range(6))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--histories", type=Path, default=Path("lab/transport/data"))
    p.add_argument("--models", type=Path, default=Path("research_models"))
    p.add_argument("--out", type=Path, default=Path("lab/transport/inputs"))
    p.add_argument("--device", default="cuda")
    run(p.parse_args())
