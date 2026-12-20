"""Predict the distribution of a separate record of an anonymous time series.

All training sites precede the six development sites. A text-only sample
is allowed at application. The observed counterpart cannot enter a forecast.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.representation_lab import irregular_basis, random_curves
from oci.representation_lab import trajectory_posterior as tp
from oci.trajectory_learning.observations import Records

from . import trajectory_mentions as cache
from .confirm_models import digest

SEED = 554321
N = 4096
FIT = ("esophagus_q01", "myeloma_q05")
CHECK = "pancreas_q03"
DROPS = ("full", "thinned")


def companion(series, group, name, ids):
    """Subset recorded measurements to the same people, retaining row order."""
    path = series / group / (name + ".npz")
    original = Records.load(path, ids)
    if name not in cache.HISTORY:
        return original
    use = np.arange(len(ids)) // 64 % cache.HISTORY[name] == 0
    idx = np.cumsum(use, dtype=np.int32) - 1
    pick = use[original.row]
    return Records(
        int(use.sum()),
        original.keys,
        idx[original.row[pick]],
        original.channel[pick],
        original.day[pick],
        original.value[pick],
    )


def thin(obs, seed):
    """Share each mask across all values on a patient's day.

    Use a patient-specific stream. Dropping or adding visits to a query
    patient must not change any other patient's measurements.
    """
    order = np.lexsort((obs.day, obs.row))
    if not len(order):
        return obs
    first = np.r_[True, (np.diff(obs.day[order]) != 0) | (np.diff(obs.row[order]) != 0)]
    # Draws are keyed by index in each person's sorted list of unique days.
    row = obs.row[order][first]
    boundaries = 1 + np.flatnonzero(np.diff(row))
    draws = np.empty(len(row), bool)
    for lo, hi in zip(
        np.r_[0, boundaries],
        np.r_[boundaries, len(row)],
        strict=True,
    ):
        rng = np.random.default_rng([seed, int(row[lo])])
        draws[lo:hi] = rng.random(hi - lo) < 0.5
    take = order[draws[np.cumsum(first) - 1]]
    return Records(
        obs.n,
        obs.keys,
        obs.row[take],
        obs.channel[take],
        obs.day[take],
        obs.value[take],
    )


def input_views(notes, n, index):
    yield "full", tp.prepare(notes, n)
    yield "thinned", tp.prepare(thin(notes, SEED + index), n)


def identity(a):
    files = [Path(x.__file__) for x in (cache, tp, irregular_basis, random_curves)] + [
        Path(__file__)
    ]
    if set(cache.HISTORY) != set(FIT) | {CHECK} or CHECK in FIT:
        raise ValueError("invalid data split")
    if not 1 <= a.epochs <= 100 or not 64 <= a.batch <= 65536:
        raise ValueError("invalid optimization budget")
    assignment = {}
    for name in cache.HISTORY:
        log = a.out / "notes" / (name + ".json")
        meta = json.loads(log.read_text())
        if meta["name"] != name or meta["data"] != digest(log.with_suffix(".npz")):
            raise ValueError("different features")
        assignment[name] = {
            "events": digest(log),
            "source": digest(a.series / "auxiliary" / (name + ".npz")),
            "tagger": meta["model"],
            "split": "fit" if name in FIT else "check",
        }
    if len({v["tagger"] for v in assignment.values()}) != 1:
        raise ValueError("different text readers")
    return {
        "assignment": assignment,
        "seed": SEED,
        "epochs": a.epochs,
        "batch": a.batch,
        "hidden": 144,
        "code": {x.name: digest(x) for x in files},
    }


def training(a, sections, start):
    arrays = []
    val = []
    for name in (*FIT, CHECK):
        group, ids = sections[name]
        if group != "auxiliary":
            raise ValueError("wrong partition")
        observed = cache.open_predictions(a.out / "notes", name, ids)
        side = companion(a.series, group, name, ids)
        if observed.n != side.n:
            raise ValueError("different patients")
        target = None
        for k, data in input_views(observed, observed.n, cache.SITES.index(name)):
            # Targets are based on the full structured cohort, then aligned
            # to channels chosen from the notes, never the reverse.
            if target is None:
                target = tp.prepare(side, side.n, keys=data.keys)
            labels = np.full_like(data.percentiles, np.nan)
            for j, key in enumerate(data.keys):
                if key in target.keys:
                    labels[:, j] = target.percentiles[:, target.keys.index(key)]
            x = data.inputs.reshape(-1, tp.INPUT)
            y = labels.reshape(-1, tp.WIDTH)
            take = np.isfinite(y).any(1)
            if not take.any():
                raise ValueError("no historical supervision")
            print(
                name,
                k,
                len(data.keys),
                int(take.sum()),
                round(time.monotonic() - start, 2),
                flush=True,
            )
            (val if name == CHECK else arrays).append((x[take], y[take]))

    def tensors(items):
        return tuple(
            torch.as_tensor(np.vstack(z), dtype=torch.float32, device=a.device)
            for z in zip(*items, strict=True)
        )

    return tensors(arrays), tensors(val)


@torch.inference_mode()
def evaluate(model, validation, batch):
    model.eval()
    x, y = validation
    total = torch.zeros(2, dtype=torch.float64, device=x.device)
    for j in range(0, len(x), batch):
        loss, n = tp.score(model(x[j : j + batch]), y[j : j + batch])
        total[0] += loss
        total[1] += n
    if total[1] <= 0 or not torch.isfinite(total).all():
        raise ValueError("invalid evaluation")
    return float((total[0] / total[1]).item())


def fit(train, val, config, output, start):
    x, y = train
    device = x.device
    torch.manual_seed(config["seed"])
    model = tp.Reader(config["hidden"]).to(device)
    batch = config["batch"]
    epochs = config["epochs"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.0004
    )
    best = np.inf
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(x), device=device)
        for j in range(0, len(x), batch):
            idx = order[j : j + batch]
            loss, n = tp.score(model(x[idx]), y[idx])
            optimizer.zero_grad(set_to_none=True)
            (loss / n.clamp_min(1)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        schedule.step()
        error = evaluate(model, val, batch)
        print(
            "epoch",
            epoch,
            round(error, 8),
            round(time.monotonic() - start, 1),
            flush=True,
        )
        if error < best:
            tmp = output.with_suffix(".partial")
            best = error
            torch.save(
                {
                    "weights": model.state_dict(),
                    "info": config,
                    "epoch": epoch,
                    "loss": best,
                },
                tmp,
            )
            tmp.replace(output)
    return best


def load(out, device="cpu"):
    entry = torch.load(out / "model.pt", map_location="cpu", weights_only=True)
    spec = entry["info"]
    if spec["code"][Path(tp.__file__).name] != digest(Path(tp.__file__)) or spec[
        "code"
    ][Path(__file__).name] != digest(Path(__file__)):
        raise ValueError("incompatible model")
    if (out / "complete").read_text().strip() != digest(out / "model.pt"):
        raise ValueError("incomplete training")
    net = tp.Reader(spec["hidden"])
    net.load_state_dict(entry["weights"])
    return net.to(device).eval(), spec


def main(a):
    start = time.monotonic()
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.10)
    spec = identity(a)
    path = a.out / "model.pt"
    final = a.out / "complete"
    if final.exists():
        _, old = load(a.out, a.device)
        if old != spec:
            raise ValueError("different completed experiment")
        print("verified", digest(path))
        return
    parts = cache.roster(a.root)
    train, check = training(a, parts, start)
    error = fit(train, check, spec, path, start)
    final.write_text(digest(path) + "\n")
    print("selected", error, digest(path), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--series", type=Path, default=Path("lab/series/data"))
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--epochs", type=int, default=18)
    main(p.parse_args())
