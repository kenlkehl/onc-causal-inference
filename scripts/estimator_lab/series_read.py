"""Fit the reusable temporal basis and score two fixed text conditions.

The only supervision is from independent observed responses on the
auxiliary populations. Projection, normalization and channel vocabulary
are frozen before drawing a development outcome.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from oci.estimator_lab.orient import residualize, whitening
from oci.note_learning.correlated import fit
from oci.note_learning.directions import Projection, covariance
from oci.trajectory_learning import encoder
from oci.trajectory_learning.observations import Records
from oci.trajectory_learning.panel import Store

from .confirm_models import digest
from .event_train import trials
from .raw_histories import split
from .sequence_trials import digest as people
from .series_fit import partitions


def axes(x, a, y, site, reference, *, count=64, penalty=0.28):
    z = residualize(x[~reference], site[~reference])
    w = whitening(z)
    u = np.zeros((len(x), w.shape[1]))
    u[~reference] = z @ w
    scores = covariance(u, a, y, site, reference)
    return fit(
        x[~reference].mean(0, dtype=np.float64),
        w,
        scores,
        (~reference).sum(),
        count=count,
        penalty=penalty,
    )


def basis(a, net, scale, meta):
    controls = {
        "reader": digest(a.net),
        "other": digest(a.other),
        "count": a.count,
        "penalty": a.penalty,
        "code": digest(Path(__file__)),
    }
    file = a.out / "basis.npz"
    settings = file.with_suffix(".json")
    if settings.is_file():
        report = json.loads(settings.read_text())
        if report["setup"] != controls or report["digest"] != digest(file):
            raise ValueError("basis files changed")
        return Projection.load(file, controls["reader"])
    groups = split(a.root, "auxiliary")
    ids, site, r, tr, va = partitions(groups)
    if meta["partitions"] != people(np.r_[tr, va, site]) or controls["other"] == meta["trials"]:
        raise ValueError("unmatched patients or repeated trial supervision")
    results = []
    for key, rows in groups:
        name = a.data / "auxiliary" / (key + ".npz")
        if digest(name) != meta["inputs"][name.name]:
            raise ValueError("training records changed")
        obs = Records.load(name, rows)
        results.append(encoder.read(net, Store([obs], scale, a.device)))
    shared = np.vstack(results)
    a.out.mkdir(exist_ok=True, parents=True)
    with (a.out / "auxiliary.npz").open("wb") as f:
        np.savez(f, rows=ids, features=shared, reader=controls["reader"])
    assignments, y = trials(a.other, np.sort(ids), ids)
    reference = np.zeros(len(ids), dtype=bool)
    reference[r] = True
    projection, stats = axes(
        shared, assignments, y, site, reference, count=a.count, penalty=a.penalty
    )
    projection.save(file, controls["reader"])
    status = {"setup": controls, "diagnostics": stats, "digest": digest(file)}
    settings.write_text(json.dumps(status, indent=2, allow_nan=False) + "\n")
    print("basis", status, flush=True)
    return projection


def run(a):
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.20)
    net, scale, meta = encoder.load(a.net, device=a.device)
    proj = basis(a, net, scale, meta)
    for key, rows in split(a.root, "develop"):
        source = a.data / "develop" / (key + ".npz")
        obs = Records.load(source, rows)
        values = encoder.read(net, Store([obs], scale, a.device))
        z = proj.transform(values)
        for group in ("develop", "indirect"):
            note = a.text / group / (key + ".npz")
            with np.load(note) as f:
                np.testing.assert_array_equal(f["rows"], rows)
                if str(f["group"]) != group:
                    raise ValueError("text condition changed")
                text = f["learned_fusion"]
                if not np.isfinite(text).all():
                    raise ValueError("incomplete note representation")
            version = digest(a.out / "basis.npz") + digest(note) + digest(source)
            dest = a.out / "values" / group / (key + ".npz")
            dest.parent.mkdir(exist_ok=True, parents=True)
            if dest.exists():
                with np.load(dest) as f:
                    if str(f["model"]) != version:
                        raise ValueError("cached version changed")
                    np.testing.assert_array_equal(rows, f["rows"])
                continue
            tmp = dest.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez(
                    f,
                    rows=rows,
                    group=group,
                    model=version,
                    learned_series=z,
                    learned_fusion=np.column_stack([text, z]),
                    learned_sequence=values,
                    learned_text=text,
                )
            tmp.replace(dest)
        print(key, z.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("net", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path, default=Path("lab/series/data"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--other", type=Path, default=Path("lab/chart_tasks/other.npz"))
    p.add_argument("--text", type=Path, default=Path("lab/neural/dirTight/values"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--penalty", type=float, default=0.28)
    run(p.parse_args())
