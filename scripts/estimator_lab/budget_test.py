"""Distinguish the number of historical responses from target sample size.

Compare with the completed, 3072-task reference under identical simulation.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from oci.learned_study import network

from . import pooled_input as sample
from . import pooled_panel as previous
from . import pooled_studies as simulator
from . import recode_test
from .confirm_models import digest
from .metrics import fingerprint, score, summary

VIEWS = ("expanded", "clutter", "nonlinear")
METHODS = ("pieces", "k1", "k8", "k64")


def setup(a):
    keys = ("learner", "inputs", "fits", "simulation", "network")
    before = recode_test.setup(a)
    ref = json.loads((a.data / "manifest.json").read_text())
    if ref["features"] != before["inputs"]:
        raise ValueError("wrong reader")
    hashes = {}
    vocab, trial = set(), set()
    for v in VIEWS:
        path = a.maps / v / "manifest.json"
        config = json.loads(path.read_text())
        if config["input"] != digest(a.data / "manifest.json") or config["view"] != v:
            raise ValueError("wrong input")
        if sorted(config["weights"]) != sorted(METHODS):
            raise ValueError("missing an observation budget")
        hashes[v] = digest(path)
        vocab.add(config["tokenizer"])
        trial.add(config["trials"])
    if len(vocab) != 1 or trial != {
        json.loads((a.fits / "calibration.json").read_text())["trials"]
    }:
        raise ValueError("inconsistent historical questions or tokenizer")
    return {
        "current": digest(Path(__file__)),
        "frozen": {k: before[k] for k in keys},
        "axis_inputs": hashes,
        "prior_script": before["code"],
    }


def matrices(a, cfg):
    a.readers = ["shared"]
    table, _ = previous.inputs(a)
    with np.load(a.data / "cohorts.npz") as f, np.load(a.features) as g:
        np.testing.assert_array_equal(f["query"], g["ids"])
    values = {}
    for v in VIEWS:
        path = a.maps / v / "manifest.json"
        if digest(path) != cfg["axis_inputs"][v]:
            raise ValueError("features changed")
        config = json.loads(path.read_text())
        for m in METHODS:
            file = path.parent / (m + ".npy")
            if digest(file) != config["weights"][m]["projected"]:
                raise ValueError("different learned embedding")
            values[v + "_" + m] = np.load(file)
        base = a.fits / (v + ".npy")
        if (
            digest(base)
            != json.loads((a.fits / "calibration.json").read_text())["fits"][v]["projected"]
        ):
            raise ValueError("different reference")
        values[v + "_k3072"] = np.load(base)
    return table, values


def run(a):
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.14)
    cfg = setup(a)
    table, values = matrices(a, cfg)
    predictor = network.load(a.model, device=a.device)
    a.out.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    for i in a.indices:
        path = a.out / f"{i}.json"
        if path.exists():
            if json.loads(path.read_text())["settings"] != cfg:
                raise ValueError("different settings in output")
            continue
        before = json.loads((a.prior / f"{i}.json").read_text())
        if before["setup"] != {**cfg["frozen"], "code": cfg["prior_script"]}:
            raise ValueError("reference results from another study or reader")
        cases = {r["sha"]: r for r in before["cases"] if r["reader"] in VIEWS}
        out = []
        for ex in simulator.cases(i, table, values, sample.SMALL, sample.LARGE):
            view, method = ex.labels["reader"].split("_")
            sha = fingerprint(ex)
            ex.labels.update(reader=view)
            if method == "k3072":
                row = cases[sha]
                if any(row[k] != v for k, v in ex.labels.items()):
                    raise ValueError("different labels for the same simulation")
            else:
                result = predictor.predict(ex.study)
                row = {**ex.labels, "sha": sha, **score(result, ex)}
            out.append({**row, "assignment_budget": method})
            if len(out) % 150 == 0:
                print(i, len(out), round(time.monotonic() - start, 1), flush=True)
        if len(out) != 900:
            raise ValueError("incomplete simulations")
        temp = path.with_suffix(".tmp")
        temp.write_text(
            json.dumps({"settings": cfg, "rows": out}, allow_nan=False, default=lambda v: v.item())
        )
        temp.replace(path)


def report(a):
    cfg = setup(a)
    rows = []
    for i in a.indices:
        data = json.loads((a.out / f"{i}.json").read_text())
        if (
            data["settings"] != cfg
            or any(r["i"] != i for r in data["rows"])
            or len(data["rows"]) != 900
        ):
            raise ValueError("unmatched settings")
        rows.extend(data["rows"])
    df = pd.DataFrame(rows)
    g = ["i", "degree", "ot", "obs", "size"]
    if (
        df.duplicated(g + ["reader", "assignment_budget"]).any()
        or df.groupby(g).size().ne(15).any()
        or df.groupby(g)[["dvar", "cvar", "tvar"]].std().max().max() > 1e-10
    ):
        raise ValueError("must have the same comparison per method")
    a.report.mkdir(exist_ok=False, parents=True)
    df.to_csv(a.report / "individual.csv", index=False)
    for name, group in [
        ("overall", []),
        ("assignment", ["obs"]),
        ("order", ["degree"]),
        ("draw", ["i"]),
    ]:
        summary(df, ["ot", "size", "reader", "assignment_budget", *group]).to_csv(
            a.report / (name + ".csv"), index=False
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+", choices=range(12))
    p.add_argument("--model", type=Path, default=Path("lab/learners/initial/best.pt"))
    p.add_argument("--data", type=Path, default=Path("lab/distributed/inputs"))
    p.add_argument("--features", type=Path, default=Path("lab/pooled/checked.npz"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--fits", type=Path, default=Path("lab/distributed/axes"))
    p.add_argument("--maps", type=Path, default=Path("lab/limited"))
    p.add_argument("--prior", type=Path, default=Path("lab/distributed/predictions"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.report is None:
        run(args)
    else:
        report(args)
