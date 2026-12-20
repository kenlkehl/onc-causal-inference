"""Read patient trajectories from an unsupervised mention dictionary.

Cohorts match the developmental path comparison. Diagnostics follow storage
of the frozen features. The treatment model never sees the diagnostic labels.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.representation_lab import amount_identity as model
from oci.representation_lab import pairing, random_curves
from oci.trajectory_learning.observations import Records

from . import path_inputs
from .confirm_models import digest
from .history import DEVELOP
from .pfn_numkm import exact_panel

N = path_inputs.N


def load(path, device):
    file = path / "model.pt"
    state = torch.load(file, map_location="cpu", weights_only=True)
    info = state["meta"]
    if (
        info != json.loads((path / "fit.json").read_text())
        or info["algorithm"] != digest(Path(model.__file__))
        or not 1 <= info["choice"] <= info["epochs"]
    ):
        raise ValueError("unexpected measurement model")
    net = model.Density(info["bins"])
    net.load_state_dict(state["net"])
    return (
        net.to(device).eval(),
        {k: v.to(device) for k, v in state["centers"].items()},
        info,
    )


def as_series(store, rows, index, slots):
    r, t, y = pairing.mentions(store)
    ordered = path_inputs.invert(store.rows, rows)[r]
    keys = tuple(f"type{j:03d}" for j in range(slots))
    return Records(len(rows), keys, ordered, index, t, y)


def diagnostic(records, n, flags, kept):
    """Train a mapping *for measurement only*, then score on separate people."""
    if (
        flags.shape != records.row.shape
        or flags.dtype.kind != "i"
        or (flags <= 0).any()
    ):
        raise ValueError("invalid compatible set")
    width = len(records.keys)
    matched = (flags > 1) & ((flags & (flags - 1)) == 0)
    slot = records.channel[matched]
    # A singleton bit k (k>=1) labels measurement k-1.
    label = np.log2(flags[matched]).astype(int) - 1
    use = records.row[matched] < n
    cross = np.zeros((width, 62), dtype=int)
    np.add.at(cross, (slot[use], label[use]), 1)
    code = cross.argmax(1)
    code[cross.sum(1) == 0] = -1
    new = ~use
    right = code[slot] == label
    retained = np.isin(slot, [records.keys.index(s) for s in kept])
    patients = records.row >= n
    subject = records.row[patients].astype("int64") * width + records.channel[patients]
    t, y = records.day[patients], records.value[patients]
    order = np.lexsort((y, t, subject))
    j = subject[order]
    times = t[order]
    starts = np.r_[0, 1 + np.flatnonzero((np.diff(j) != 0) | (np.diff(times) != 0))]
    conflict = np.zeros(len(starts), dtype=bool)
    if len(patients) and len(order):
        conflict = np.minimum.reduceat(y[order], starts) != np.maximum.reduceat(
            y[order], starts
        )
    return {
        "tested": int(new.sum()),
        "correct": int((new & right).sum()),
        "selected": int((new & retained).sum()),
        "kept_correct": int((new & right & retained).sum()),
        "mentions": int(patients.sum()),
        "occupied": len(starts) if len(order) else 0,
        "mixed": int(conflict.sum()),
        "context": int(use.sum()),
        "keys": int((cross.sum(1) > 0).sum()),
    }


def run(a):
    start = time.monotonic()
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.11)
    net, centers, info = load(a.out, a.device)
    template = next(iter(info["sources"].values()))
    folder = a.out / "values/develop"
    folder.mkdir(parents=True, exist_ok=True)
    for i in a.indices:
        key = DEVELOP[i]
        with np.load(
            a.work / "recorded/develop" / (key + ".npz"), allow_pickle=False
        ) as f:
            rows = f["rows"]
        if len(rows) != N + 512:
            raise ValueError("wrong patients")
        store, source = exact_panel(a, key, rows)
        if any(
            source[k] != template[k]
            for k in ("encoder", "codec", "code", "vocab", "block")
        ):
            raise ValueError("changed PFN input")
        spec = {
            "input": source,
            "reader": digest(a.out / "model.pt"),
            "algorithm": digest(Path(random_curves.__file__)),
            "code": digest(Path(__file__)),
        }
        indices = model.infer(net, centers, store.anchors)
        if len(indices) != len(model.MODES):
            raise ValueError("missing dictionaries")
        inputs = {}
        chosen = {}
        path = folder / (key + ".npz")
        for name, index in indices.items():
            records = as_series(store, rows, index, info["slots"])
            inputs["view_bins_" + name], chosen[name] = random_curves.features(
                records, N
            )
        if path.exists():
            with np.load(path, allow_pickle=False) as f:
                if spec != json.loads(str(f["identity"])):
                    raise ValueError("changed reader")
                np.testing.assert_array_equal(f["rows"], rows)
                for k, v in inputs.items():
                    np.testing.assert_allclose(f[k], v, atol=1.0e-6, equal_nan=True)
        else:
            tmp = path.with_suffix(".partial")
            with tmp.open("wb") as f:
                np.savez(
                    f,
                    rows=rows,
                    identity=json.dumps(spec, sort_keys=True),
                    group="develop",
                    **inputs,
                )
            tmp.replace(path)
        print(
            key,
            "frozen",
            len(store.values),
            {k: v.shape[1] for k, v in inputs.items()},
            round(time.monotonic() - start, 1),
            flush=True,
        )
        if a.audit:
            # No information from here can affect the saved representations.
            codes = torch.load(
                a.work / "matched/tagger.pt", map_location="cpu", weights_only=True
            )["labels"]
            truth = Records.load(a.series / (key + ".npz"), rows)
            flags = pairing.match(store, truth, rows, codes)
            results = {
                name: diagnostic(
                    as_series(store, rows, ix, info["slots"]), N, flags, chosen[name]
                )
                for name, ix in indices.items()
            }
            path.with_suffix(".json").write_text(
                json.dumps(results, sort_keys=True, indent=2) + "\n"
            )
            print(
                key,
                [(k, z["correct"], z["tested"]) for k, z in results.items()],
                round(time.monotonic() - start, 1),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, choices=range(6), nargs="+")
    p.add_argument("--work", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--series", type=Path, default=Path("lab/series/data/develop"))
    p.add_argument("--raw", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--block", type=int, default=64)
    p.add_argument("--device", default="cuda")
    p.add_argument("--audit", action="store_true")
    p.set_defaults(group="develop")
    run(p.parse_args())
