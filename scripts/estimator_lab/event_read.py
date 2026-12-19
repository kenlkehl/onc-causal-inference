"""Use learned continuous-time summaries on new histories, without outcomes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.directions import Projection
from oci.note_learning.events import EventConfig, EventReader, EventStore

from .confirm_models import digest
from .event_cache import load
from .raw_histories import split


def run(a):
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.12)
    weights = a.model / "best.pt"
    saved = torch.load(weights, map_location="cpu", weights_only=True)
    reader = EventReader(EventConfig(**saved["info"]["config"]))
    reader.load_state_dict(saved["weights"], strict=True)
    reader.eval().to(a.device)
    basisfile = a.model / "basis.npz"
    stamp = digest(basisfile)
    if json.loads(basisfile.with_suffix(".json").read_text())["basis"] != stamp:
        raise ValueError("wrong trial basis")
    basis = Projection.load(basisfile, digest(weights))
    for group in a.groups:
        path = a.out / group
        path.mkdir(parents=True, exist_ok=True)
        samples = split(a.root, group)
        for i in a.indices:
            key, rows = samples[i]
            name = key + ".npz"
            src = load(a.records, group, key, rows, saved["info"]["source"])
            enc = reader.predict(EventStore(src, a.device))
            value = basis.transform(enc)
            arrays = {"learned_events": enc, "learned_basis": value}
            identity = stamp
            if a.local:
                with np.load(a.local / group / name) as f:
                    np.testing.assert_array_equal(rows, f["rows"])
                    if str(f["group"]) != group:
                        raise ValueError("different documentation")
                    other = f["learned_local"]
                    arrays["learned_fusion"] = np.column_stack((value, other))
                    identity += str(f["model"])
            out = path / name
            if out.exists():
                with np.load(out) as f:
                    if str(f["model"]) != identity or str(f["group"]) != group:
                        raise ValueError("changed model")
                    np.testing.assert_array_equal(rows, f["rows"])
                continue
            tmp = out.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez(f, rows=rows, group=group, model=identity, **arrays)
            tmp.replace(out)
            print(key, group, enc.shape, value.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("records", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+", choices=range(6))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument(
        "--groups", nargs="+", choices=["develop", "indirect"], default=["develop", "indirect"]
    )
    p.add_argument("--local", type=Path)
    p.add_argument("--device", default="cuda")
    run(p.parse_args())
