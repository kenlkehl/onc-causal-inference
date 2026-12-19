"""Measure full residual searches on the predeclared development problems."""

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.representation_lab import contrast

from . import clean_panel, metrics, reader_panel
from .confirm_models import digest
from .history import DEVELOP


def collect(a, i):
    name = DEVELOP[i]
    selected = json.loads((a.panels / name / (a.view + ".json")).read_text())
    raw, columns, _ = clean_panel.inputs(i)
    inputs, version = reader_panel.payload(i, a.paths, [a.view])
    if (
        selected["spec"]["inputs"] != version[a.view]
        or selected["spec"]["name"] != a.view
    ):
        raise ValueError("need the same feature matrices as the reference")
    used = {
        "scan": digest(Path(contrast.__file__)),
        "evaluation": digest(Path(__file__)),
        "spec": selected["spec"],
        "block": a.block,
    }
    return used, selected["cases"], raw, columns, inputs[a.view]


def run(a):
    start = time.monotonic()
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.21)
        torch.set_float32_matmul_precision("highest")
    for i in a.indices:
        conditions, ref, raw, cols, x = collect(a, i)
        trials = clean_panel.studies(
            i, ("ready",), reader=lambda _, r=raw, c=cols, m=x: (r, c, {"ready": m})
        )
        target = a.output / a.view / (DEVELOP[i] + ".json")
        if target.exists():
            if json.loads(target.read_text())["inputs"] != conditions:
                raise ValueError("different scan")
            continue
        rows = []
        for ex, r in zip(trials, ref, strict=True):
            if metrics.fingerprint(ex) != r["sha"]:
                raise ValueError("different studies")
            pred, updates = contrast.fit(ex.study, device=a.device, block=a.block)
            diagnostic = {}
            for k, v in updates.items():
                b = dataclasses.asdict(v)
                b.pop("value")
                b["spread"] = float(np.std(v.value) * ex.study.unit / ex.unit)
                diagnostic[k] = b
            scores = {k: metrics.score(values, ex) for k, values in pred.items()}
            scores["selected"] = r["scores"]["selected"]
            scores["orthogonal"] = r["scores"]["orthogonal"]
            scores["means"] = r["scores"]["means"]
            rows.append(
                {
                    "case": r["sha"],
                    "labels": r["labels"],
                    "scores": scores,
                    "diagnostics": diagnostic,
                }
            )
            print(
                i,
                len(rows),
                ex.labels["law"],
                ex.labels["ot"],
                round(updates["triple"].maximum, 2),
                round(time.monotonic() - start, 1),
                flush=True,
            )
        reader_panel.atomic(target, {"inputs": conditions, "studies": rows})


def report(a):
    import pandas as pd

    stats = []
    rows = []
    for i in a.indices:
        name = DEVELOP[i]
        path = a.output / a.view / (name + ".json")
        doc = json.loads(path.read_text())
        conditions, ref, *_ = collect(a, i)
        if doc["inputs"] != conditions or len(doc["studies"]) != 15:
            raise ValueError("missing cases or stale search")
        for r, e in zip(doc["studies"], ref, strict=True):
            if r["case"] != e["sha"] or r["labels"] != e["labels"]:
                raise ValueError("different population")
            for m, v in r["scores"].items():
                rows.append({**r["labels"], "method": m, **v})
            for key, d in r["diagnostics"].items():
                stats.append({**r["labels"], "method": key, **d})
    target = a.output / a.view / "summary"
    target.mkdir(exist_ok=True, parents=True)
    df = pd.DataFrame(rows)
    if df.duplicated(["cohort", "ot", "law", "method"]).any():
        raise ValueError("duplicate measurement")
    df.to_csv(target / "cases.csv", index=False)
    pd.DataFrame(stats).to_csv(target / "evidence.csv", index=False)
    for tag, cols in (("overall", []), ("cohort", ["cohort"]), ("law", ["law"])):
        metrics.summary(df, ["ot", "method", *cols]).to_csv(
            target / (tag + ".csv"), index=False
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("indices", type=int, nargs="+", choices=range(len(DEVELOP)))
    p.add_argument("--panels", type=Path, default=Path("lab/reader_work/dev"))
    p.add_argument(
        "--paths",
        nargs="+",
        type=Path,
        default=[Path("lab/neural/dirPaired/values/develop")],
    )
    p.add_argument("--view", default="learned_fusion")
    p.add_argument("--device", default="cuda")
    p.add_argument("--block", type=int, default=768)
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    if a.report:
        report(a)
    else:
        run(a)
