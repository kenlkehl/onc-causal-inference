"""Replay the learned numeric tagger and lock two sequence representations.

No treatments, responses or simulator columns are opened. Rebuild each prior
curve matrix from its corresponding source before accepting a new panel.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.representation_lab import irregular_basis, pairing, random_curves
from oci.trajectory_learning.observations import Records

from . import match_read, path_inputs, pfn_numkm
from .confirm_models import digest
from .history import DEVELOP

N = path_inputs.N
SOURCES = {
    "notes": ("view_temporal", "inferred"),
    "records": ("view_longitudinal", "observed"),
}


def replay(a, net, path, rows, tagger):
    with np.load(path, allow_pickle=False) as f:
        info = json.loads(str(f["identity"]))
        np.testing.assert_array_equal(rows, f["rows"])
        refs = [f[t] for t in ("view_readings", "view_changes", "view_counts")]
    if (
        info["model"] != digest(tagger)
        or info["threshold"] != 0.8
        or info["tagger"] != digest(Path(pairing.__file__))
    ):
        raise ValueError("changed measurement reader")
    store, source = pfn_numkm.exact_panel(a, path.stem, rows)
    if source != info["input"]:
        raise ValueError("changed number cache")
    tagged = pairing.predict(net, store, min_probability=info["threshold"])
    for p, q in zip(pairing.summarize(tagged), refs, strict=True):
        np.testing.assert_allclose(
            p[pfn_numkm.align(store.rows, rows)],
            q,
            rtol=1e-4,
            atol=1e-5,
            equal_nan=True,
        )
    obs = tagged.records
    aligned = Records(
        obs.n,
        obs.keys,
        path_inputs.invert(store.rows, rows)[obs.row],
        obs.channel,
        obs.day,
        obs.value,
    )
    return random_curves.by_day(aligned, tagged.score)


def images(obs, schema, clock):
    fitted = irregular_basis.Basis.fit(obs, N, clock=clock)
    if tuple(k.key for k in fitted.modes) != tuple(schema):
        raise ValueError("different channel selection")
    wide = fitted.transform(obs, rank=6, counts=True)
    narrow = wide.reshape(obs.n, -1, 8)[:, :, [0, 1, 2, 6]].reshape(obs.n, -1)
    return narrow, wide


def prepare(a, net, name):
    root = a.work
    prev = root / "pathway/inputs" / (name + ".npz")
    tagger = root / "matched/tagger.pt"
    old = root / "matched/values/develop" / (name + ".npz")
    src = a.series / (name + ".npz")
    dest = a.out / "inputs" / (name + ".npz")
    tagged = a.out / "mentions" / (name + ".npz")
    key = {
        "reader": digest(tagger),
        "replay": digest(old),
        "recorded": digest(src),
        "model": digest(Path(random_curves.__file__)),
        "n": N,
    }
    with np.load(prev, allow_pickle=False) as f:
        rows = f["rows"]
        info = json.loads(str(f["identity"]))
        if (
            str(f["group"]) != "develop"
            or len(rows) != N + 512
            or not all(info[k] == v for k, v in key.items())
        ):
            raise ValueError("incompatible comparison")
        refs = {s: (f[k], tuple(f[h])) for s, (k, h) in SOURCES.items()}
    akey = {
        **key,
        "prepare": digest(Path(__file__)),
        "tagger": digest(Path(pairing.__file__)),
        "cache": digest(Path(pfn_numkm.__file__)),
        "alignment": digest(Path(path_inputs.__file__)),
    }
    if not tagged.exists():
        tagged.parent.mkdir(exist_ok=True, parents=True)
        replay(a, net, old, rows, tagger).save(
            tagged, rows, json.dumps(akey, sort_keys=True)
        )
    identity = {
        **akey,
        "extracted": digest(tagged),
        "curves": digest(prev),
        "basis": digest(Path(irregular_basis.__file__)),
    }
    if dest.exists():
        with np.load(dest, allow_pickle=False) as f:
            np.testing.assert_array_equal(rows, f["rows"])
            if json.loads(str(f["identity"])) != identity:
                raise ValueError("sequence setting changed")
        return
    data = {}
    for label, (values, keys) in refs.items():
        obs = (
            Records.load(tagged, rows, json.dumps(akey, sort_keys=True))
            if label == "notes"
            else Records.load(src, rows)
        )
        x, schema = random_curves.features(obs, N)
        np.testing.assert_allclose(x, values, rtol=1e-4, atol=1e-5, equal_nan=True)
        if schema != keys:
            raise ValueError("different earlier schema")
        data["schema_" + label] = np.array(schema)
        for clock in ("both", "visit"):
            base = "view_" + label + "_" + clock
            data[base], data[base + "_wide"] = images(obs, schema, clock)
    dest.parent.mkdir(exist_ok=True, parents=True)
    temp = dest.with_suffix(".partial")
    with temp.open("wb") as f:
        np.savez(
            f,
            rows=rows,
            group="develop",
            identity=json.dumps(identity, sort_keys=True),
            **data,
        )
    temp.replace(dest)


def main(a):
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.10)
    net, _ = match_read.load(a.work / "matched/tagger.pt", a.device)
    start = time.monotonic()
    for i in a.indices:
        prepare(a, net, DEVELOP[i])
        print(i, DEVELOP[i], round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, choices=range(len(DEVELOP)), nargs="+")
    p.add_argument("--work", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--series", type=Path, default=Path("lab/series/data/develop"))
    p.add_argument("--raw", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--block", type=int, default=64)
    p.add_argument("--device", default="cuda")
    p.set_defaults(group="develop")
    main(p.parse_args())
