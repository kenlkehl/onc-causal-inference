"""Precompute labels-free trajectory features. No treatment data are loaded."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.representation_lab import pairing, random_curves
from oci.trajectory_learning.observations import Records

from .confirm_models import digest
from .history import DEVELOP
from .match_read import load
from .pfn_numkm import align, exact_panel

N = 4096


def invert(rows, wanted):
    order = align(rows, wanted)
    copy = np.empty_like(order)
    copy[order] = np.arange(len(order))
    np.testing.assert_array_equal(rows, wanted[copy])
    return copy


def prepare(a, i, net):
    key = DEVELOP[i]
    path = a.work / "matched" / "values" / "develop" / (key + ".npz")
    with np.load(path, allow_pickle=False) as f:
        rows = f["rows"]
        if len(rows) != N + 512 or str(f["group"]) != "develop":
            raise ValueError("need development records")
        info = json.loads(str(f["identity"]))
        refs = [f[t] for t in ("view_readings", "view_changes", "view_counts")]
    src = a.series / (key + ".npz")
    identity = {
        "reader": digest(a.work / "matched" / "tagger.pt"),
        "replay": digest(path),
        "recorded": digest(src),
        "code": digest(Path(__file__)),
        "model": digest(Path(random_curves.__file__)),
        "n": N,
    }
    if (
        info["model"] != identity["reader"]
        or info["threshold"] != 0.8
        or info["tagger"] != digest(Path(pairing.__file__))
    ):
        raise ValueError("incompatible measurement tagger")
    dest = a.out / (key + ".npz")
    if dest.exists():
        with np.load(dest, allow_pickle=False) as f:
            if identity != json.loads(str(f["identity"])):
                raise ValueError("changed inputs")
            np.testing.assert_array_equal(rows, f["rows"])
        return
    store, source = exact_panel(a, key, rows)
    if source != info["input"]:
        raise ValueError("unmatched cache")
    data = pairing.predict(net, store, min_probability=info["threshold"])
    for new, r in zip(pairing.summarize(data), refs, strict=True):
        np.testing.assert_allclose(
            new[align(store.rows, rows)], r, rtol=1.0e-4, atol=1.0e-5, equal_nan=True
        )
    obs = data.records
    inferred = Records(
        obs.n,
        obs.keys,
        invert(store.rows, rows)[obs.row],
        obs.channel,
        obs.day,
        obs.value,
    )
    del store
    extracted, schema = random_curves.features(inferred, N, data.score)
    ref = Records.load(src, rows)
    raw_curve, codes = random_curves.features(ref, N)
    tmp = dest.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez(
            f,
            rows=rows,
            group="develop",
            identity=json.dumps(identity, sort_keys=True),
            view_temporal=extracted,
            view_longitudinal=raw_curve,
            inferred=np.array(schema),
            observed=np.array(codes),
        )
    tmp.replace(dest)
    print(
        key,
        len(schema),
        len(codes),
        np.isfinite(extracted).mean().round(4),
        np.isfinite(raw_curve).mean().round(4),
        flush=True,
    )


def run(a):
    start = time.monotonic()
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.12)
    a.out.mkdir(parents=True, exist_ok=True)
    net, _ = load(a.work / "matched" / "tagger.pt", a.device)
    for i in a.indices:
        prepare(a, i, net)
        print("finished", i, round(time.monotonic() - start, 1), flush=True)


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
    p.set_defaults(group="develop")
    run(p.parse_args())
