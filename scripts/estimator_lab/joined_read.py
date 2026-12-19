"""Estimate a single set of treatment-study features from two frozen readers.

No clinical concepts, variable roles, known effect factors or query
patient outcomes are inputs. Auxiliary response files are observed only.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.directions import Projection
from oci.note_learning.events import EventStore
from oci.note_learning.full_text import Architecture, FullReader

from .confirm_models import digest
from .event_train import groups, trials
from .extra_panel import checksum
from .raw_histories import split
from .series_read import axes
from .trial_summary import pool


def join(text, numeric, patients, others):
    """Align independent caches on people without incorporating IDs in features."""
    if (
        len(patients) != len(others)
        or not np.array_equal(np.sort(patients), np.sort(others))
        or len(np.unique(patients)) != len(patients)
        or len(text) != len(patients)
        or len(numeric) != len(others)
    ):
        raise ValueError("mismatched patient sets")
    arg = np.argsort(others)
    order = arg[np.searchsorted(others[arg], patients)]
    if not np.array_equal(others[order], patients):
        raise ValueError("misaligned series")
    joined = np.column_stack((text, numeric[order]))
    if not np.isfinite(joined).all():
        raise ValueError("fusion needs both modalities")
    return joined


def key(a):
    return {
        "net": digest(a.net),
        "time": digest(a.series),
        "trials": digest(a.joined),
        "time_inputs": digest(a.numeric / "auxiliary.npz"),
        "max_axes": a.count,
        "penalty": a.penalty,
    }


def learn(a):
    settings = key(a)
    identity = checksum(settings)
    data = a.out / "basis.npz"
    check = a.out / "basis.json"
    if check.exists():
        doc = json.loads(check.read_text())
        if doc["settings"] != settings or doc["sha256"] != digest(data):
            raise ValueError("different readers")
        return Projection.load(data, identity), doc
    spec, _model, obs, all_ids, ids, site, r, _, _ = groups(a)
    if spec["trials"] == settings["trials"] or settings["trials"] == digest(a.earlier):
        raise ValueError("need a new set of generated responses")
    state = torch.load(a.net, map_location="cpu", weights_only=True)
    reader = FullReader(Architecture(**state["config"]))
    reader.load_state_dict(state["reader"], strict=True)
    reader.to(a.device).eval()
    x = pool(reader, EventStore(obs, a.device), mixed=torch.device(a.device).type == "cuda")
    with np.load(a.numeric / "auxiliary.npz") as f:
        if str(f["reader"]) != settings["time"]:
            raise ValueError("wrong time model")
        features = join(x, f["features"], ids, f["rows"])
    print(features.shape, flush=True)
    treatment, y = trials(a.joined, all_ids, ids)
    ref = np.zeros(len(ids), bool)
    ref[r] = True
    projection, stats = axes(features, treatment, y, site, ref, count=a.count, penalty=a.penalty)
    a.out.mkdir(exist_ok=True, parents=True)
    projection.save(data, identity)
    info = {"settings": settings, "diagnostics": stats, "sha256": digest(data)}
    check.write_text(json.dumps(info, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(stats, flush=True)
    return projection, info


def run(a):
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.21)
    start = time.monotonic()
    matrix, doc = learn(a)
    if a.fit_only:
        return
    if torch.device(a.device).type != "cuda":
        raise ValueError("development panel uses cached BF16 representations")
    for group in ("develop", "indirect"):
        for key_, ids in split(a.root, group):
            name = key_ + ".npz"
            text = a.encoded / group / name
            numbers = a.numeric / "values" / group / name
            local = a.local / group / name
            with np.load(text) as t, np.load(numbers) as s, np.load(local) as u:
                for f in (t, s, u):
                    if str(f["group"]) != group:
                        raise ValueError("wrong notes")
                if str(t["model"]) != doc["settings"]["net"] or not bool(t["bf16"]):
                    raise ValueError("different sequence weights")
                np.testing.assert_array_equal(t["rows"], ids)
                np.testing.assert_array_equal(u["rows"], ids)
                if not str(s["model"]).startswith(digest(a.numeric / "basis.npz")):
                    raise ValueError("different numeric reader")
                x = join(t["learned_sequence"], s["learned_sequence"], ids, s["rows"])
                shared = matrix.transform(x)
                values = np.column_stack((shared, u["learned_local"]))
            path = a.out / "values" / group / name
            path.parent.mkdir(exist_ok=True, parents=True)
            version = doc["sha256"] + digest(text) + digest(numbers) + digest(local)
            if path.exists():
                with np.load(path) as old:
                    if str(old["model"]) != version:
                        raise ValueError("changed version")
                    np.testing.assert_array_equal(old["rows"], ids)
                    np.testing.assert_allclose(old["learned_fusion"], values)
                continue
            tmp = path.with_suffix(".partial")
            with tmp.open("wb") as f:
                np.savez(
                    f,
                    rows=ids,
                    model=version,
                    group=group,
                    learned_basis=shared,
                    learned_fusion=values,
                )
            tmp.replace(path)
            print(group, key_, values.shape, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--fit-only", action="store_true")
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--net", type=Path, default=Path("lab/neural/parallel/best.pt"))
    p.add_argument("--series", type=Path, default=Path("lab/series/reader/best.pt"))
    p.add_argument("--records", type=Path, default=Path("lab/events/parallel"))
    p.add_argument("--encoded", type=Path, default=Path("lab/neural/parallel/values"))
    p.add_argument("--numeric", type=Path, default=Path("lab/neural/combinedSeries"))
    p.add_argument("--outcomes", type=Path, default=Path("lab/chart_tasks/parallel.npz"))
    p.add_argument("--earlier", type=Path, default=Path("lab/chart_tasks/other.npz"))
    p.add_argument("--joined", type=Path, default=Path("lab/chart_tasks/joined.npz"))
    p.add_argument("--local", type=Path, default=Path("lab/neural/p2additive/values"))
    p.add_argument("--count", type=int, default=80)
    p.add_argument("--penalty", type=float, default=0.31)
    run(p.parse_args())
