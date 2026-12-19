"""Open development comparisons with matching factual inputs for all methods."""

import argparse
import json
import time
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import torch

from oci.estimator_lab import network as regression
from oci.learned_study import (
    coupling,
    evidence,
    mixture,
    network,
    posterior,
    rescreen,
    search,
)

from . import banks, clean_panel, neural_panel
from .confirm_models import digest
from .history import DEVELOP
from .metrics import fingerprint, score, summary

DATASETS = ("hard", "clinical", "cancel", "dense500", "dose", "notes_develop", "charts")
READERS = {
    "correlated": ("dirTight", "learned_fusion"),
    "measurements": ("volumeadditive", "learned_soft"),
    "orthogonal": ("p2additive", "learned_fusion"),
    "reference": ("dirTight", None),
}


def trials(a, i):
    if a.panel != "charts":
        for ex in banks.studies(a.panel, i):
            yield ex, a.banks / a.panel / str(i)
        return
    key = DEVELOP[i]
    for tag in a.readers:
        name, view = READERS[tag]
        data = neural_panel.inputs(i, a.group, a.notes / name / "values")
        folder = a.learned / key
        if view is None:
            view = neural_panel.REFERENCE[a.group]
            folder = a.banks / ("clean" if a.group == "develop" else "remainder") / str(i)
        for ex in clean_panel.studies(i, reader=lambda _, v=data: v, views=(view,)):
            ex.labels.update(reader=tag, group=a.group)
            yield ex, folder


def get_inputs(study, cache, device, refine):
    if cache is not None and cache.exists():
        row = torch.load(cache, map_location=device, weights_only=True)
        return evidence.Evidence(**row)
    fit = evidence.prepare(study, device=device, refine=refine)
    if cache is not None:
        cache.parent.mkdir(exist_ok=True, parents=True)
        tmp = cache.with_suffix(".partial")
        row = {k: z for k, z in vars(fit).items() if k not in ("query", "context")}
        row["context"] = {k: t.cpu() for k, t in fit.context.items()}
        row["query"] = fit.query.cpu().clone()
        torch.save(row, tmp)
        tmp.replace(cache)
    return fit


def contract(a):
    code = [
        Path(p.__file__)
        for p in (network, evidence, coupling, mixture, posterior, rescreen, search)
    ] + [Path(__file__)]
    weights = {t: digest(a.models / t / a.select) for t in a.variants}
    return {
        "models": weights,
        "refine": a.refine,
        "reader": a.readers if a.panel == "charts" else None,
        "group": a.group,
        "regression": digest(a.regression),
        "panel": a.panel,
        "version": {p.name: digest(p) for p in code},
        "budget": asdict(search.DEFAULT),
    }


def compare(a):
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.16)
    start = time.monotonic()
    neural = {t: network.load(a.models / t / a.select, device=a.device) for t in a.variants}
    fixed = regression.load(a.regression)
    _, est, dig = banks.strategy(True)
    cfg = contract(a)
    if any(net.config.refine for net in neural.values()) and not a.refine:
        raise ValueError("a model was trained on the expanded screen, specify --refine")
    key = sha256(
        json.dumps(
            [
                a.refine,
                cfg["budget"],
                *[cfg["version"][k + ".py"] for k in ["search", "rescreen", "evidence"]],
            ],
            sort_keys=True,
        ).encode()
    ).hexdigest()
    a.out.mkdir(parents=True, exist_ok=True)
    for i in a.indices:
        name = a.out / f"{i}.json"
        if name.exists():
            if json.loads(name.read_text())["config"] != cfg:
                raise ValueError("setup changed")
            continue
        rows = []
        for j, (ex, folder) in enumerate(trials(a, i)):
            sha = fingerprint(ex)
            if not (folder / (sha + ".npz")).exists() and not a.fit_reference:
                raise ValueError(f"missing cached comparator {i} {ex.labels}")
            folder.mkdir(parents=True, exist_ok=True)
            bank = banks.predictions(ex, folder, 84, dig, est)
            if not all(bank.support):
                raise ValueError("follow-up insufficient in reference")
            wt = regression.channel_weights(bank.features, fixed)
            preds = {"ensemble": regression.combine(ex.study, bank, wt)}
            cached = a.cache / key / (sha + ".pt") if a.cache else None
            inputs = get_inputs(ex.study, cached, a.device, a.refine)
            for t, net in neural.items():
                preds[t] = net.respond(inputs).double().cpu().numpy()
            metrics = {t: score(y, ex) for t, y in preds.items()}
            rows.append({"labels": ex.labels, "sha": sha, "scores": metrics})
            if j % 12 == 11:
                print(i, j + 1, round(time.monotonic() - start, 1), flush=True)
        tmp = name.with_suffix(".partial")
        tmp.write_text(
            json.dumps({"config": cfg, "cases": rows}, allow_nan=False, default=lambda z: z.item())
        )
        tmp.replace(name)
        print("done", i, len(rows), round(time.monotonic() - start, 1), flush=True)


def report(a):
    import pandas as pd

    cfg = contract(a)
    rows = []
    for i in a.indices:
        f = json.loads((a.out / f"{i}.json").read_text())
        if f["config"] != cfg or len(f["cases"]) == 0:
            raise ValueError("incorrect comparison")
        for case in f["cases"]:
            values = case["scores"]
            if set(values) != {"ensemble", *a.variants}:
                raise ValueError("incomplete comparison")
            for tag, v in values.items():
                rows.append({**case["labels"], "method": tag, "sha": case["sha"], "index": i, **v})
    df = pd.DataFrame(rows)
    if df.duplicated(["sha", "method"]).any():
        raise ValueError("duplicate study")
    a.report.mkdir(parents=True, exist_ok=False)
    df.to_csv(a.report / "cases.csv", index=False)
    keys = ["ot", "method"]
    if a.panel == "charts":
        keys += ["reader", "group"]
    for category in ("overall", "law", "index", "n", "p", "order", "view", "obs", "form"):
        if category != "overall" and category not in df:
            continue
        group = keys + ([] if category == "overall" else [category])
        summary(df, group).to_csv(a.report / (category + ".csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("panel", choices=DATASETS)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--device", default="cuda")
    p.add_argument("--variants", nargs="+", default=["initial"])
    p.add_argument("--select", default="best.pt")
    p.add_argument("--group", default="develop", choices=list(neural_panel.REFERENCE))
    p.add_argument(
        "--readers", nargs="+", choices=list(READERS), default=["correlated", "reference"]
    )
    p.add_argument("--models", type=Path, default=Path("lab/learners"))
    p.add_argument("--notes", type=Path, default=Path("lab/neural"))
    p.add_argument("--cache", type=Path)
    p.add_argument("--banks", type=Path, default=Path("lab/banks2"))
    p.add_argument("--learned", type=Path, default=Path("lab/learned_banks"))
    p.add_argument("--regression", type=Path, default=Path("lab/release/regression.npz"))
    p.add_argument("--fit-reference", action="store_true")
    p.add_argument("--report", type=Path)
    p.add_argument("--refine", action="store_true")
    a = p.parse_args()
    if a.report:
        report(a)
    else:
        compare(a)
