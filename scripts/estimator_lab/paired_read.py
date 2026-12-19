"""Freeze the self-supervised record reader and project it on new cancer cohorts.

No private clinical concepts, trial assignments or outcomes enter training,
unsupervised choice of coordinate system, or feature extraction.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.estimator_lab.orient import residualize, whitening
from oci.note_learning.correlated import fit
from oci.note_learning.directions import Projection
from oci.note_learning.full_text import Architecture, SequenceStore, batches
from oci.paired_records.spectrum import Paired
from oci.trajectory_learning import encoder as time_network
from oci.trajectory_learning.panel import Scale, Store

from . import paired_histories as source
from .confirm_models import digest


def axes(x, targets, group, *, rank=48, penalty=0.23):
    """Find a small set of text directions related to recurring time patterns."""
    if len(x) != len(targets) or x.ndim != 2 or targets.ndim != 2 or group.shape != (len(x),):
        raise ValueError("unmatched paired training views")
    z = residualize(x, group)
    scale = whitening(z)
    w = residualize(targets, group)
    sd = np.sqrt(np.mean(w * w, axis=0))
    keep = sd > max(1.0e-8, sd.mean() * 1.0e-4)
    v = (w[:, keep] / sd[keep]).clip(-6, 6)
    v = residualize(v, group)
    v /= np.maximum(v.std(0), 0.01)
    assoc = v.T @ (z @ scale) / len(x)
    return fit(x.mean(0, dtype=np.float64), scale, assoc, len(x), count=rank, penalty=penalty)


def load(path, device):
    blob = torch.load(path, weights_only=True, map_location="cpu")
    info = json.loads(path.with_suffix(".json").read_text())
    if (
        blob.get("format") != "paired_histories_v1"
        or digest(path) != info["sha"]
        or blob["tokenizer"] != info["tokenizer"]
        or blob["epoch"] != info["epoch"]
    ):
        raise ValueError("wrong paired reader")
    scale = Scale(**blob["scale"])
    with torch.random.fork_rng(devices=[]):
        model = Paired(
            Architecture(**blob["config"]), time_network.Config(**blob["timing"]), blob["rank"]
        )
        model.load_state_dict(blob["params"], strict=True)
    return model.eval().to(device), scale, info


@torch.no_grad()
def encode(model, text, series, *, length=128, limit=6144, batch=32, bf16=False, auxiliary=False):
    if model.training or series.n != len(text.patient) - 1:
        raise ValueError("need a frozen reader and linked people")
    sizes = text.sizes(length)
    left, right, local, ids = [], [], [], []
    for ix in batches(np.arange(len(sizes)), sizes, patients=batch, tiles=limit):
        inp = text.pack(ix, length)
        obs = series.batch(ix)
        with torch.autocast(text.device.type, dtype=torch.bfloat16, enabled=bf16):
            f, g = model(inp, obs, limit=limit)
            if auxiliary:
                local.append(model.series.local(obs).flatten(1).float().cpu().numpy())
        left.append(f.cpu().numpy())
        right.append(g.cpu().numpy())
        ids.append(ix)
    order = np.argsort(np.concatenate(ids))
    if not np.array_equal(np.concatenate(ids)[order], np.arange(len(sizes))):
        raise ValueError("missing patient")
    return tuple(np.concatenate(v)[order] for v in (left, right, local) if v)


def prepare(a, model, scale, info):
    settings = {
        "reader": info["sha"],
        "tokenizer": info["tokenizer"],
        "rank": a.rank,
        "penalty": a.penalty,
        "mixed": a.bf16,
        "source": digest(Path(__file__)),
    }
    names = ("text", "series")
    manifest = a.out / "dimensions.json"
    if manifest.exists():
        d = json.loads(manifest.read_text())
        if d["settings"] != settings or any(
            d["files"][k] != digest(a.out / f"{k}.npz") for k in names
        ):
            raise ValueError("different mapping or data")
        return tuple(Projection.load(a.out / f"{k}.npz", info["sha"]) for k in names)
    data = source.build(a)
    if scale != data.scale or any(data.meta[t] != info[t] for t in data.meta):
        raise ValueError("different source population")
    z = encode(model, data.text, data.time, length=a.length, bf16=a.bf16, auxiliary=True)
    ix = data.train
    views, details = [], {}
    for key, x in zip(names, z[:2], strict=True):
        basis, stats = axes(x[ix], z[-1][ix], data.site[ix], rank=a.rank, penalty=a.penalty)
        basis.save(a.out / f"{key}.npz", info["sha"])
        views.append(basis)
        details[key] = stats
    files = {k: digest(a.out / f"{k}.npz") for k in names}
    manifest.write_text(
        json.dumps(
            {"settings": settings, "details": details, "files": files},
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print("basis", details, flush=True)
    return tuple(views)


def run(a):
    start = time.monotonic()
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.35)
    model, scale, meta = load(a.model, a.device)
    if digest(a.data / "tokenizer.json") != meta["tokenizer"]:
        raise ValueError("changed tokenizer")
    a.out.mkdir(exist_ok=True, parents=True)
    left, right = prepare(a, model, scale, meta)
    version = digest(a.out / "dimensions.json")
    for group in a.groups:
        cohorts = source.split(a.root, group)
        for j in a.indices:
            key, people = cohorts[j]
            dst = a.out / "values" / group / (key + ".npz")
            if dst.exists():
                with np.load(dst) as f:
                    if str(f["model"]) != version or str(f["group"]) != group:
                        raise ValueError("reader changed")
                    np.testing.assert_array_equal(people, f["rows"])
                continue
            text, time_data, permutation = source.pair(
                a.data, a.series, group, key, meta["tokenizer"], people
            )
            txt = SequenceStore(text, meta["vocab"], device=a.device, cache=False)
            store = Store([time_data], scale, a.device)
            x, z = encode(model, txt, store, length=a.length, bf16=a.bf16)
            x, z = x[permutation], z[permutation]
            u, v = left.transform(x), right.transform(z)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                np.savez(
                    stream,
                    model=version,
                    group=group,
                    rows=people,
                    learned_raw=x,
                    learned_numeric=z,
                    learned_text=u,
                    learned_series=v,
                    learned_fusion=np.column_stack([u, v]),
                )
            tmp.replace(dst)
            print(key, group, u.shape, v.shape, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+", choices=range(6))
    p.add_argument(
        "--groups", nargs="+", choices=["develop", "indirect"], default=["develop", "indirect"]
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--series", type=Path, default=Path("lab/series/data"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--rank", type=int, default=48)
    p.add_argument("--length", type=int, default=128)
    p.add_argument("--penalty", type=float, default=0.23)
    p.add_argument("--bf16", action="store_true")
    run(p.parse_args())
