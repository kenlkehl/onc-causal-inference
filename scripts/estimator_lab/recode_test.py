"""Compare recovery of useful treatment directions in distributed note embeddings.

Use the same nested context patients and assignments as the pooled panel.
All auxiliary maps precede target assignment. The optional ICA uses only
context rows and is recalculated when the number of context patients changes.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from oci.estimator_lab.basis import sources, whiten
from oci.learned_study import network

from . import pooled_input as sample
from . import pooled_panel as previous
from . import pooled_studies as simulator
from .confirm_models import digest
from .metrics import fingerprint, score, summary


def matrices(a):
    raw = json.loads((a.data / "manifest.json").read_text())
    cfg = json.loads((a.fits / "calibration.json").read_text())
    if digest(a.data / "manifest.json") != cfg["input"] or digest(a.features) != raw["features"]:
        raise ValueError("wrong data or calibration")
    a.readers = ["shared", "rotated", "structured", "notes"]
    table, base = previous.inputs(a)
    with np.load(a.data / "cohorts.npz") as f, np.load(a.features) as g:
        np.testing.assert_array_equal(f["query"], g["ids"])
    values = {}
    for k, info in cfg["fits"].items():
        file = a.fits / (k + ".npy")
        if info["projected"] != digest(file):
            raise ValueError("changed learned coordinates")
        values[k] = np.load(file)
    # ICA only sees the first n people for the n-patient study.
    full = base["rotated"]
    for n in [sample.SMALL, sample.LARGE]:
        z = np.vstack((full[:n], full[sample.LARGE :]))
        u, _ = sources(whiten(z, n), n, 24)
        data = np.zeros((len(full), u.shape[1]))
        data[:n], data[sample.LARGE :] = u[:n], u[n:]
        values[f"ica_{n}"] = data
    return table, base, values


def setup(a):
    return {
        "learner": digest(a.model),
        "inputs": digest(a.features),
        "fits": digest(a.fits / "calibration.json"),
        "simulation": digest(Path(simulator.__file__)),
        "code": digest(Path(__file__)),
        "network": digest(Path(network.__file__)),
    }


def run(a):
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.14)
    learner = network.load(a.model, device=a.device)
    t = time.monotonic()
    cfg = setup(a)
    table, base, views = matrices(a)
    a.out.mkdir(parents=True, exist_ok=True)
    for i in a.indices:
        path = a.out / f"{i}.json"
        if path.exists():
            if json.loads(path.read_text())["setup"] != cfg:
                raise ValueError("mismatched settings")
            continue
        # Verify the exact baseline case and response identity before
        # evaluating any new representation on the accompanying patients.
        original = json.loads((a.previous / f"{i}.json").read_text())
        spec = original["version"]
        if any(
            spec[k] != value
            for k, value in [
                ("features", cfg["inputs"]),
                ("model", cfg["learner"]),
                ("simulation", cfg["simulation"]),
                ("script", digest(Path(previous.__file__))),
            ]
        ):
            raise ValueError("comparison conditions differ")
        by_id = {r["sha"]: r for r in original["cases"]}
        results = []
        for ex in simulator.cases(i, table, {**base, **views}, sample.SMALL, sample.LARGE):
            name = ex.labels["reader"]
            if name.startswith("ica_") and name != f"ica_{ex.study.n}":
                continue
            sha = fingerprint(ex)
            if name in base:
                row = by_id[sha]
                if any(row[k] != v for k, v in ex.labels.items()):
                    raise ValueError("unmatched baseline labels")
                results.append(row)
            else:
                pred = learner.predict(ex.study)
                if name.startswith("ica_"):
                    ex.labels.update(reader="ica")
                results.append({**ex.labels, "sha": sha, **score(pred, ex)})
            if len(results) % 90 == 0:
                print(i, len(results), round(time.monotonic() - t, 1), flush=True)
        if len(results) != 540:
            raise ValueError("incomplete conditions")
        temp = path.with_suffix(".tmp")
        temp.write_text(
            json.dumps(
                {"setup": cfg, "cases": results}, allow_nan=False, default=lambda x: x.item()
            )
        )
        temp.replace(path)


def report(a):
    cfg = setup(a)
    rows = []
    for i in a.indices:
        run = json.loads((a.out / f"{i}.json").read_text())
        if (
            run["setup"] != cfg
            or len(run["cases"]) != 540
            or any(v["i"] != i for v in run["cases"])
        ):
            raise ValueError("invalid comparison")
        rows.extend(run["cases"])
    df = pd.DataFrame(rows)
    group = ["i", "degree", "ot", "obs", "size"]
    if (
        df.duplicated(group + ["reader"]).any()
        or df.groupby(group).size().ne(9).any()
        or df.groupby(group)[["dvar", "cvar", "tvar"]].std().max().max() > 1.0e-10
    ):
        raise ValueError("incomplete paired comparison")
    a.report.mkdir(parents=True, exist_ok=False)
    df.to_csv(a.report / "cases.csv", index=False)
    for key, by in [
        ("overall", []),
        ("assignment", ["obs"]),
        ("order", ["degree"]),
        ("context", ["i"]),
        ("detailed", ["i", "degree", "obs"]),
    ]:
        summary(df, ["size", "reader", "ot", *by]).to_csv(a.report / f"{key}.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--model", type=Path, default=Path("lab/learners/initial/best.pt"))
    p.add_argument("--data", type=Path, default=Path("lab/distributed/inputs"))
    p.add_argument("--features", type=Path, default=Path("lab/pooled/checked.npz"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--fits", type=Path, default=Path("lab/distributed/axes"))
    p.add_argument("--previous", type=Path, default=Path("lab/pooled/paired/initial"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    if a.report:
        report(a)
    else:
        run(a)
