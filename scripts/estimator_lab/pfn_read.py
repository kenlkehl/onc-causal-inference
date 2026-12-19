"""Compute reusable patient measurements with a frozen PFN-style note reader.

A second, independent panel of observed auxiliary responses estimates the
directions across the patient representation. No outcomes are accessed for
patients in any of the downstream studies.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.directions import Projection
from oci.representation_lab import readers

from .confirm_models import digest
from .event_train import trials
from .pfn_learn import arguments, population, read
from .pfn_numkm import align, exact_panel
from .raw_histories import split
from .reader_holdout import select
from .series_read import axes


def extract(net, store, rows, batch, device):
    order = align(store.rows, rows)
    x = read(net.reader, store, order, batch, device).cpu().numpy()
    if x.shape != (len(rows), net.cfg.width) or not np.isfinite(x).all():
        raise ValueError("invalid patient encoding")
    return x


def checkpoint(file, device):
    ckpt = torch.load(file, weights_only=True, map_location="cpu")
    cfg = readers.Config(**ckpt["info"]["config"])
    net = readers.Model(cfg)
    net.load_state_dict(ckpt["weights"])
    return net.eval().to(device), ckpt["info"]["spec"]


def basis(a, net, meta, reader):
    out = a.out / "projection"
    out.mkdir(exist_ok=True, parents=True)
    file = out / "axes.npz"
    panel = out / "shared.npz"
    manifest = out / "summary.json"
    control = {
        "model": reader,
        "count": a.count,
        "penalty": a.penalty,
        "other": digest(a.other),
        "code": digest(Path(__file__)),
    }
    if control["other"] == meta["trials"]:
        raise ValueError("must use independent trials to orient latent coordinates")
    if manifest.exists():
        used = json.loads(manifest.read_text())
        if (
            control != used["control"]
            or used["axes"] != digest(file)
            or used["panel"] != digest(panel)
        ):
            raise ValueError("incompatible projection or settings")
        return Projection.load(file, reader)
    info, store, _, _, site, ref, _ = population(a)
    if info != meta or net.cfg.targets != a.targets:
        raise ValueError("inputs do not match fitted reader")
    ids = np.sort(np.concatenate([r for _, r in split(a.root, "auxiliary")]))
    assignment, y = trials(a.other, ids, store.rows)
    x = extract(net, store, store.rows, a.batch, a.device)
    proj, stats = axes(x, assignment, y, site, ref, count=a.count, penalty=a.penalty)
    with panel.open("xb") as f:
        np.savez(f, features=x, rows=store.rows, site=site, ref=ref, model=reader)
    proj.save(file, reader)
    report = {
        "diagnostics": stats,
        "control": control,
        "axes": digest(file),
        "panel": digest(panel),
    }
    manifest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("projection", x.shape, proj.basis.shape, flush=True)
    return proj


def measurements(a, key, rows, net, meta, reader, proj):
    path = a.out / "values" / a.group / (key + ".npz")
    path.parent.mkdir(exist_ok=True, parents=True)
    axes_path = a.out / "projection/axes.npz"
    expected = next(iter(meta["records"].values()))
    name = "view_" + net.cfg.kind
    store, source = exact_panel(a, key, rows)
    for tag in ("codec", "encoder", "vocab", "code", "block"):
        if source[tag] != expected[tag]:
            raise ValueError("input encoding changed")
    if np.intersect1d(
        store.rows, np.concatenate([r for _, r in split(a.root, "auxiliary")])
    ).size:
        raise ValueError("leakage from reader fitting")
    data = json.dumps(
        {"model": reader, "source": source, "axes": digest(axes_path)}, sort_keys=True
    )
    if path.exists():
        with np.load(path, allow_pickle=False) as f:
            np.testing.assert_array_equal(f["rows"], rows)
            if str(f["identity"]) != data or not np.allclose(
                f[name], proj.transform(f["unprojected"]), rtol=1.0e-5, atol=1.0e-5
            ):
                raise ValueError("stored features inconsistent")
        return
    x = extract(net, store, rows, a.batch, a.device)
    z = proj.transform(x)
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez(
            f,
            rows=rows,
            group=a.group,
            identity=data,
            unprojected=x,
            **{name: z.astype(np.float32)},
        )
    tmp.replace(path)


def run(a):
    start = time.perf_counter()
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.30)
    file = a.out / "best.pt"
    reader = digest(file)
    net, meta = checkpoint(file, a.device)
    proj = basis(a, net, meta, reader)
    if a.group == "extra":
        a.raw = a.extra
        groups = select(a.root)
    else:
        groups = split(a.root, a.group)
    for j in a.indices:
        if not 0 <= j < len(groups):
            raise ValueError("invalid patient panel")
        key, rows = groups[j]
        measurements(a, key, rows, net, meta, reader, proj)
        print(key, len(rows), round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    arguments(p)
    p.add_argument("indices", type=int, nargs="*")
    p.add_argument("--block", type=int, default=64)
    p.add_argument("--extra", type=Path, default=Path("lab/reader_work"))
    p.add_argument(
        "--group", choices=["develop", "indirect", "extra"], default="develop"
    )
    p.add_argument("--other", type=Path, default=Path("lab/chart_tasks/other.npz"))
    p.add_argument("--count", type=int, default=80)
    p.add_argument("--penalty", type=float, default=0.31)
    run(p.parse_args())
