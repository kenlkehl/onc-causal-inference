"""Compare sparse dictionaries of shared measurements from auxiliary observations."""

import argparse
import json
from pathlib import Path

import numpy as np

from oci.note_learning.correlated import fit
from oci.note_learning.directions import Projection

from .confirm_models import digest
from .history import DEVELOP
from .raw_histories import split


def learn(a):
    status = {
        "summary": digest(a.summary),
        "count": a.count,
        "penalty": a.penalty,
        "iterations": a.iterations,
        "threshold": a.threshold,
    }
    output = a.out / "basis.npz"
    meta = output.with_suffix(".json")
    if meta.exists():
        info = json.loads(meta.read_text())
        if info["settings"] != status or info["matrix"] != digest(output):
            raise ValueError("changed training distribution or basis")
        return Projection.load(output, info["network"]), info
    with np.load(a.summary, allow_pickle=False) as f:
        identity = str(f["reader"])
        proj, stats = fit(
            f["center"],
            f["transform"],
            f["associations"],
            int(f["n"]),
            count=a.count,
            iterations=a.iterations,
            penalty=a.penalty,
            threshold=a.threshold,
        )
        mixed = bool(f["mixed"])
    output.parent.mkdir(exist_ok=True, parents=True)
    proj.save(output, identity)
    info = {
        "settings": status,
        "network": identity,
        "diagnostics": stats,
        "mixed": mixed,
        "matrix": digest(output),
    }
    meta.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print(stats, flush=True)
    return proj, info


def run(a):
    matrix, info = learn(a)
    for group in a.groups:
        people = split(a.root, group)
        for i in a.indices:
            key, ids = people[i]
            name = key + ".npz"
            if key != DEVELOP[i]:
                raise ValueError("input cohort mismatch")
            with np.load(a.encoded / group / name) as f, np.load(a.local / group / name) as h:
                for v in (f, h):
                    np.testing.assert_array_equal(ids, v["rows"])
                    if str(v["group"]) != group:
                        raise ValueError("wrong reading condition")
                if str(f["model"]) != info["network"] or bool(f["bf16"]) != info["mixed"]:
                    raise ValueError("wrong sequence reader")
                z = matrix.transform(f["learned_sequence"])
                x = h["learned_local"]
                ident = info["matrix"] + str(h["model"])
            out = a.out / "values" / group / name
            out.parent.mkdir(exist_ok=True, parents=True)
            if out.exists():
                with np.load(out) as d:
                    np.testing.assert_array_equal(ids, d["rows"])
                    if str(d["model"]) != ident or str(d["group"]) != group:
                        raise ValueError("cached reader mismatch")
                continue
            tmp = out.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez(
                    f,
                    rows=ids,
                    group=group,
                    model=ident,
                    learned_basis=z,
                    learned_fusion=np.column_stack((z, x)),
                )
            tmp.replace(out)
            print(group, key, z.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("summary", type=Path)
    p.add_argument("encoded", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int, choices=range(6))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument(
        "--groups", nargs="+", choices=["develop", "indirect"], default=["develop", "indirect"]
    )
    p.add_argument("--local", type=Path, default=Path("lab/neural/p2additive/values"))
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--penalty", type=float, default=0.19)
    p.add_argument("--threshold", type=float, default=2.5)
    p.add_argument("--iterations", type=int, default=30)
    run(p.parse_args())
