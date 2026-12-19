"""Fit correlated measurements with sparse, trial-specific product regressions."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.estimator_lab.orient import residualize, whitening
from oci.learned_axes.task_orientation import basis
from oci.representation_lab import predictive_dictionary as learn

from . import response_axes
from .confirm_models import digest
from .joined_read import join
from .raw_histories import split
from .reader_features import save

KEYS = ("start", "additive", "products")


def location(x, site, train, valid):
    """Remove group offsets with means of the orientation-fit people only."""
    result = np.empty((len(x), x.shape[1]), dtype=np.float64)
    if np.intersect1d(train, valid).size or len(site) != len(x):
        raise ValueError("need aligned disjoint groups")
    result.fill(0.0)
    for k in np.unique(site):
        rows = train[site[train] == k]
        include = np.flatnonzero(site == k)
        if not len(rows):
            raise ValueError("group absent from historical training")
        result[include] = x[include] - x[rows].mean(0, dtype=np.float64)
    return result


def fit(a):
    begin = time.monotonic()

    def log(*args):
        print(round(time.monotonic() - begin, 1), *args, flush=True)

    x, y, site, t, v, info = response_axes.aux(a)
    info.update(
        fit_script=digest(Path(__file__)),
        code=digest(Path(learn.__file__)),
        historical=a.traincode,
        rate=a.rate,
        projection=a.penalty,
    )
    center = x[t].mean(0, dtype=np.float64)
    w = whitening(residualize(x[t], site[t]))
    z = torch.as_tensor(location(x, site, t, v) @ w, dtype=y.dtype, device=y.device)
    cut = 2 * a.fit
    rows = torch.as_tensor(t, device=y.device)
    valid = torch.as_tensor(v, device=y.device)
    y0 = y[:, :cut].index_select(0, rows)
    z0 = z.index_select(0, rows)
    holdout = z.index_select(0, valid), y[:, :cut].index_select(0, valid), site[v]
    log("training", len(t), z.shape[1], y0.shape[1])
    y1 = learn.working(y0, site[t])[0]
    c = ((y1.T @ z0) / len(y1)).cpu().double().numpy()
    del y1
    initial, stats = basis(
        np.zeros(len(c.T)), np.eye(len(c.T)), c, len(t), count=a.rank, penalty=a.penalty
    )
    d0 = torch.as_tensor(initial.basis, dtype=y.dtype, device=y.device)
    log("dictionary", stats)
    rng = np.random.default_rng(a.seed + 1)
    draws = rng.permutation(t)[: 3 * 4096].reshape(3, 4096)
    traces = {}
    validation = {}
    mapping = {}
    for key in KEYS:
        if key == "start":
            d = d0
        else:
            d, tr = learn.train(
                z0,
                y0,
                site[t],
                d0,
                holdout,
                pairs=key == "products",
                level=a.level,
                steps=a.steps,
                rate=a.rate,
                log=lambda row, key=key: log(
                    key, {k: round(j, 6) for k, j in row.items()}
                ),
            )
            traces[key] = tr
        mapping[key] = w @ d.cpu().double().numpy()
        validation[key] = {}
        for pair in (False, True):
            tag = "products" if pair else "main"
            results = [
                learn.audit(z, y[:, cut:], site, p, v, d, pairs=pair, level=a.traincode)
                for p in draws
            ]
            validation[key][tag] = results
            log(
                key,
                tag,
                {
                    k: round(np.mean([q[k] for q in results]), 6).item()
                    for k in results[0]
                },
            )
    a.out.mkdir(exist_ok=False, parents=True)
    fn = a.out / "map.npz"
    np.savez(fn, center=center, **mapping)
    doc = {
        "spec": info,
        "training": stats,
        "map": digest(fn),
        "trace": traces,
        "validation": validation,
    }
    (a.out / "fit.json").write_text(
        json.dumps(doc, sort_keys=True, allow_nan=False, indent=2) + "\n"
    )


def export(a):
    spec = json.loads((a.out / "fit.json").read_text())
    info = spec["spec"]
    fn = a.out / "map.npz"
    if digest(fn) != spec["map"] or info["mode"] != a.mode:
        raise ValueError("unexpected dictionary")
    with np.load(fn) as f:
        maps = {k: f[k] for k in KEYS}
        center = f["center"]
    for name, rows in split(a.root, "develop"):
        filename = name + ".npz"
        file = a.encoded / "develop" / filename
        identity = {"reader": digest(file), "mapping": spec["map"]}
        with np.load(file) as f:
            np.testing.assert_array_equal(f["rows"], rows)
            if (
                str(f["model"]) != info["reader"]
                or str(f["group"]) != "develop"
                or not bool(f["bf16"])
            ):
                raise ValueError("changed encoder")
            x = f["learned_sequence"]
        if a.mode == "joined":
            obs = a.numeric / "values" / "develop" / filename
            identity["series"] = digest(obs)
            with np.load(obs) as f:
                if str(f["group"]) != "develop" or not str(f["model"]).startswith(
                    info["series_readout"]
                ):
                    raise ValueError("changed numeric reader")
                x = join(x, f["learned_sequence"], rows, f["rows"])
        values = {"view_" + a.mode + "_" + k: (x - center) @ m for k, m in maps.items()}
        save(a.out / "values" / "develop" / filename, identity, rows, "develop", values)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("mode", choices=["text", "joined"])
    p.add_argument("--export-only", action="store_true")
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--net", type=Path, default=Path("lab/neural/parallel/best.pt"))
    p.add_argument("--series", type=Path, default=Path("lab/series/reader/best.pt"))
    p.add_argument("--numeric", type=Path, default=Path("lab/neural/combinedSeries"))
    p.add_argument("--encoded", type=Path, default=Path("lab/neural/parallel/values"))
    p.add_argument(
        "--outcomes", type=Path, default=Path("lab/chart_tasks/parallel.npz")
    )
    p.add_argument("--records", type=Path, default=Path("lab/events/parallel"))
    p.add_argument("--joined", type=Path, default=Path("lab/chart_tasks/joined.npz"))
    p.add_argument("--earlier", type=Path, default=Path("lab/chart_tasks/other.npz"))
    p.add_argument("--seed", type=int, default=843912)
    p.add_argument("--rank", type=int, default=80)
    p.add_argument("--fit", type=int, default=2048)
    p.add_argument("--level", type=float, default=0.034)
    p.add_argument("--rate", type=float, default=0.04)
    p.add_argument("--traincode", type=float, default=0.05)
    p.add_argument("--penalty", type=float, default=0.31)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.set_num_threads(1)
    if not args.export_only:
        if torch.device(args.device).type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.4)
        fit(args)
    export(args)
