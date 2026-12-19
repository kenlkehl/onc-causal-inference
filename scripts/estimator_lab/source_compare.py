"""Pair source-aware and uniform searches on the same development examples.

The bank cache is optional for the prediction code. It accelerates tests
when the comparison is run on exactly the same observations. No identity
or simulator argument can enter the source-prior fit.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab import network

from . import banks, source_prior
from .metrics import fingerprint, score, summary


def features(width):
    # Fixed output layout of the version 1 reader for these tests.
    if width < 204:
        raise ValueError("expected complete note representation")
    return np.repeat(np.arange(4), [128, 24, 52, width - 204])


def variants(study, groups, bank, model, device):
    if not all(bank.support):
        raise ValueError("unsupported follow-up")
    weights = network.channel_weights(bank.features, model)
    standard = network.combine(study, bank, weights)
    deviation = bank.design()[:, 3] @ weights[3]
    result = {"locked": (standard, np.zeros(3))}
    ev = source_prior.discover(study, groups, device)
    for name, f, odds in (
        ("uniform", 0.0, 0.2),
        ("balanced", 0.5, 0.2),
        ("local", 0.9, 0.2),
        ("assertive", 0.5, 1.0),
    ):
        result[name] = source_prior.replace_variation(
            standard, deviation, study, ev, source_mass=f, odds=odds
        )
    return result


VIEWS = {
    "serial": ["expanded"],
    "within": ["within"],
    "lexical": ["remaining+additional", "large+pairs+visits+local"],
    "clean": ["large+pairs+visits", "large+pairs+visits+table"],
}


def identification(model):
    h = hashlib.sha256()
    for path in (model, Path(source_prior.__file__), Path(__file__)):
        h.update(path.read_bytes())
    h.update(banks.strategy(True)[2].encode())
    return h.hexdigest()


def run(a, idx, panel):
    start = time.monotonic()
    _, build, digest = banks.strategy(True)
    model = network.load(a.model)
    key = identification(a.model)
    folder = a.out / panel
    folder.mkdir(parents=True, exist_ok=True)
    cases = 0
    for j, ex in enumerate(banks.studies(panel, idx)):
        if ex.labels["view"] not in VIEWS[panel]:
            continue
        dest = folder / f"{idx}_{j}.json"
        if dest.exists():
            data = json.loads(dest.read_text())
            if data["implementation"] != key or data["sha"] != fingerprint(ex):
                raise ValueError("stale predictions")
            continue
        cache = a.banks / panel / str(idx)
        if not (cache / (fingerprint(ex) + ".npz")).exists():
            raise FileNotFoundError("run the development panel first")
        bank = banks.predictions(ex, cache, 84, digest, build)
        inputs = features(ex.study.x.shape[1])
        pred = variants(ex.study, inputs, bank, model, a.device)
        result = {
            "sha": fingerprint(ex),
            "labels": {
                **ex.labels,
                "panel": panel,
                "cohort_index": idx,
                "reader": ex.labels.get("version", ex.labels["view"]),
            },
            "implementation": key,
            "device": a.device,
            "scores": {
                k: {**score(x, ex), "prob1": p[0], "prob2": p[1], "prob3": p[2]}
                for k, (x, p) in pred.items()
            },
        }
        tmp = dest.with_suffix(".partial")
        tmp.write_text(json.dumps(result, allow_nan=False, default=lambda x: x.item()) + "\n")
        tmp.replace(dest)
        cases += 1
        if cases % 5 == 0 or cases == 1:
            print(idx, panel, cases, round(time.monotonic() - start, 1), flush=True)


def report(a):
    rows = []
    key = identification(a.model)
    for panel in a.panels:
        for idx in a.indices:
            seen = set()
            for f in sorted((a.out / panel).glob(f"{idx}_*.json")):
                value = json.loads(f.read_text())
                if value["implementation"] != key or value["sha"] in seen:
                    raise ValueError("invalid results")
                seen.add(value["sha"])
                for name, v in value["scores"].items():
                    rows.append({**value["labels"], "method": name, **v})
            if len(seen) != {"serial": 21, "within": 33, "lexical": 30, "clean": 30}[panel]:
                raise ValueError(f"unfinished {panel} {idx} {len(seen)}")
    fr = pd.DataFrame(rows)
    a.report.mkdir(parents=True, exist_ok=False)
    fr.to_csv(a.report / "cases.csv", index=False)
    for name, columns in [
        ("main", ["ot", "panel", "reader", "method"]),
        ("terms", ["ot", "panel", "reader", "law", "method"]),
        ("null", ["ot", "panel", "reader", "method"]),
        ("pair", ["ot", "method"]),
        ("triples", ["ot", "method"]),
    ]:
        pick = fr
        if name == "null":
            pick = fr[fr.law.isin(["null", "constant"])]
        if name == "pair":
            pick = fr[fr.law.isin(["pair", "labs", "timing"])]
        if name == "triples":
            pick = fr[fr.law.isin(["three", "triple", "joint", "mixed"])]
        if not pick.empty:
            out = summary(pick, columns)
            out = out.merge(
                pick.groupby(columns, as_index=False)[["prob1", "prob2", "prob3"]].mean(),
                on=columns,
            )
            out.to_csv(a.report / (name + ".csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("indices", nargs="+", type=int, choices=range(6))
    p.add_argument("--panels", nargs="+", choices=VIEWS, default=list(VIEWS))
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=Path("lab/guided"))
    p.add_argument("--report", type=Path)
    p.add_argument("--model", type=Path, default=Path("lab/release/regression.npz"))
    p.add_argument("--banks", type=Path, default=Path("lab/banks2"))
    args = p.parse_args()
    if args.report:
        report(args)
    else:
        for i in args.indices:
            for k in args.panels:
                run(args, i, k)
