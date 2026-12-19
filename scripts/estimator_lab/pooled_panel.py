"""Paired multicohort chart experiment with read-only model inputs."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from oci.estimator_lab import network as ensemble

from . import pooled_input as data
from . import pooled_studies as simulator
from .confirm_models import digest
from .metrics import fingerprint, score, summary

READERS = ("notes", "shared", "structured", "rotated")


def inputs(a):
    with np.load(a.features, allow_pickle=False) as f:
        expected = data.partition(data.split(a.root, "develop"))
        np.testing.assert_array_equal(f["ids"], expected)
        meta = json.loads(str(f["meta"]))
        if (
            meta["group"] != "develop"
            or meta["small"] != data.SMALL
            or meta["large"] != data.LARGE
            or meta["q"] != data.Q
            or meta["script"] != digest(Path(data.__file__))
        ):
            raise ValueError("different study population")
        x = f["features"]
    w = int(meta["w"])
    recorded = np.load(a.root / "train" / "documented.fp64.npy", mmap_mode="r")[expected, :70]
    if not np.isfinite(x).all() or x.shape[0] != len(recorded):
        raise ValueError("unaligned features")
    perm = np.random.default_rng(890001)
    orth = np.linalg.qr(perm.standard_normal((w, w)))[0]
    values = {
        "notes": x,
        "shared": x[:, :w],
        "rotated": x[:, :w] @ orth,
        "structured": recorded[:, perm.permutation(recorded.shape[1])],
    }
    return recorded, {k: values[k] for k in a.readers}


def spec(a, name):
    weight = a.regression if name == "ensemble" else a.models / name / "best.pt"
    return {
        "model": digest(weight),
        "features": digest(a.features),
        "simulation": digest(Path(simulator.__file__)),
        "script": digest(Path(__file__)),
        "readers": a.readers,
    }


def build(a, name):
    if name == "ensemble":
        fixed = ensemble.load(a.regression)

        def predict(s):
            pred = ensemble.predict(s, fixed)
            return np.column_stack((pred["mu0"], pred["mu1"]))

        return predict
    import torch

    from oci.learned_study import network

    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.15)
    return network.load(a.models / name / "best.pt", device=a.device).predict


def predict(a):
    start = time.monotonic()
    recorded, views = inputs(a)
    for name in a.methods:
        version = spec(a, name)
        model = build(a, name)
        d = a.out / name
        d.mkdir(exist_ok=True, parents=True)
        for i in a.indices:
            f = d / f"{i}.json"
            if f.exists():
                if json.loads(f.read_text())["version"] != version:
                    raise ValueError("model changed")
                continue
            results = []
            for ex in simulator.cases(i, recorded, views, data.SMALL, data.LARGE):
                values = model(ex.study)
                results.append({**ex.labels, "sha": fingerprint(ex), **score(values, ex)})
                if len(results) % 12 == 0:
                    print(name, i, len(results), round(time.monotonic() - start, 1), flush=True)
            tmp = f.with_suffix(".partial")
            tmp.write_text(
                json.dumps({"version": version, "cases": results}, allow_nan=False) + "\n"
            )
            tmp.replace(f)


def report(a):
    import pandas as pd

    combined = []
    for name in a.methods:
        version = spec(a, name)
        for i in a.indices:
            x = json.loads((a.out / name / f"{i}.json").read_text())
            if x["version"] != version or len(x["cases"]) != 60 * len(a.readers):
                raise ValueError("incomplete prediction")
            for row in x["cases"]:
                if row["i"] != i:
                    raise ValueError("shuffled study")
                combined.append({**row, "method": name})
    results = pd.DataFrame(combined)
    keys = ["i", "degree", "ot", "obs", "size", "reader"]
    counts = results.groupby(keys)
    if (
        counts.sha.nunique().ne(1).any()
        or results.duplicated(keys + ["method"]).any()
        or counts.size().ne(len(a.methods)).any()
    ):
        raise ValueError("different factual inputs")
    if results.groupby(keys[:3])[["cvar", "tvar", "dvar"]].std().max().max() > 1.0e-9:
        raise ValueError("different query means")
    a.report.mkdir(parents=True, exist_ok=False)
    results.to_csv(a.report / "cases.csv", index=False)
    groups = ["method", "reader", "ot", "size"]
    for label, by in [
        ("overall", []),
        ("order", ["degree"]),
        ("size", ["scale"]),
        ("assignment", ["obs"]),
        ("detailed", ["degree", "scale", "obs"]),
        ("study", ["i", "degree"]),
    ]:
        summary(results, groups + by).to_csv(a.report / (label + ".csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int)
    p.add_argument("--features", type=Path, default=Path("lab/pooled/checked.npz"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--models", type=Path, default=Path("lab/learners"))
    p.add_argument("--regression", type=Path, default=Path("lab/release/regression.npz"))
    p.add_argument("--readers", nargs="+", choices=READERS, default=list(READERS))
    p.add_argument("--methods", nargs="+", default=["initial"])
    p.add_argument("--report", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.report:
        report(a)
    else:
        predict(a)
