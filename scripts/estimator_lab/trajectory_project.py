"""Apply the distributional reader to dated notes alone. Keep forecasts separate."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from oci.representation_lab import trajectory_posterior as tp

from . import trajectory_fit as fit
from . import trajectory_mentions as cache
from .confirm_models import digest
from .history import DEVELOP

METHODS = ("plugin", "hard", "soft", "rank")


def verify(data, size):
    if set(data) != set(METHODS):
        raise ValueError("wrong measurements")
    for v in data.values():
        if v.shape != size or not (np.abs(v) <= 1.0 + 1e-6).all():
            raise ValueError("wrong probabilities")
    if not np.array_equal(data["hard"], np.where(data["soft"] >= 0, 1.0, -1.0)):
        raise ValueError("different directions")


def forecasts(out, site, drop):
    path = out / "predicted" / site / (drop + ".npz")
    meta = json.loads(path.with_suffix(".json").read_text())
    if (
        meta["forecast"] != digest(path)
        or meta["cohort"] != site
        or meta["view"] != drop
        or meta["model"] != digest(out / "model.pt")
        or meta["script"] != digest(Path(__file__))
        or meta["events"] != digest(out / "notes" / (site + ".json"))
        or meta["context"] != fit.N
    ):
        raise ValueError("different projections")
    with np.load(path, allow_pickle=False) as f:
        keys = tuple(f["keys"].tolist())
        ids = f["rows"]
        matrices = {k: f[k] for k in METHODS}
    if (
        len(set(keys)) != len(keys)
        or not keys
        or len(ids) != fit.N + 512
        or len(np.unique(ids)) != len(ids)
    ):
        raise ValueError("invalid patients or channels")
    verify(matrices, (len(ids), len(keys), tp.WIDTH))
    return ids, keys, matrices


def project(a):
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.10)
    model, config = fit.load(a.out, a.device)
    tag = config["assignment"][fit.CHECK]["tagger"]
    groups = cache.roster(a.root)
    start = monotonic()
    for i in a.indices:
        site = DEVELOP[i]
        group, ids = groups[site]
        if (
            group != "develop"
            or site in config["assignment"]
            or len(ids) != fit.N + 512
        ):
            raise ValueError("wrong cohort")
        log = a.out / "notes" / (site + ".json")
        if json.loads(log.read_text())["model"] != tag:
            raise ValueError("different tagger")
        notes = cache.open_predictions(a.out / "notes", site, ids)
        folder = a.out / "predicted" / site
        folder.mkdir(parents=True, exist_ok=True)
        for drop, data in fit.input_views(notes, fit.N, cache.SITES.index(site)):
            file = folder / (drop + ".npz")
            meta = file.with_suffix(".json")
            if not meta.exists():
                values = tp.predict(model, data)
                verify(values, (len(ids), len(data.keys), tp.WIDTH))
                temp = file.with_suffix(".part")
                with temp.open("wb") as f:
                    np.savez(f, rows=ids, keys=data.keys, **values)
                temp.replace(file)
                entry = {
                    "cohort": site,
                    "model": digest(a.out / "model.pt"),
                    "events": digest(log),
                    "script": digest(Path(__file__)),
                    "forecast": digest(file),
                    "context": fit.N,
                    "view": drop,
                }
                temp.write_text(json.dumps(entry, sort_keys=True, indent=2))
                temp.replace(meta)
            patients, keys, _ = forecasts(a.out, site, drop)
            np.testing.assert_array_equal(patients, ids)
            if data.keys != keys:
                raise ValueError("wrong measurement names")
            print(site, drop, len(keys), round(monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    p.add_argument(
        "--indices", type=int, nargs="+", choices=range(6), default=list(range(6))
    )
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    project(p.parse_args())
