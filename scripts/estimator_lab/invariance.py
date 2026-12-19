"""Dependence on arbitrary study conventions in a separate development audit.

Re-label the very same patients, then map the estimates back before scoring.
Versions below differ only in the conventions available at the interface.
"""

import argparse
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.network import channel_weights, combine, load

from .banks import predictions, strategy
from .development import panel
from .metrics import score, summary


def transform(s, action):
    if action == "arms":
        return replace(s, a=1.0 - s.a), lambda v: v[:, ::-1]
    if action == "endpoint":
        if s.outcome == "binary":
            return replace(s, y=1.0 - s.y), lambda v: 1.0 - v
        if s.outcome == "continuous":
            return replace(s, y=12.3 - 3.1 * s.y), lambda v: (12.3 - v) / 3.1
        return replace(s, y=s.y / 365.25, horizon=s.horizon / 365.25), lambda v: v * 365.25
    rng = np.random.default_rng(811811)
    if action == "columns":
        left = s.x.shape[1] - s.embedded
        ix = np.r_[rng.permutation(left), left + rng.permutation(s.embedded)]
        target = replace(s, x=s.x[:, ix], query=s.query[:, ix])
    elif action == "context":
        ix = rng.permutation(s.n)
        event = s.event[ix] if s.event is not None else None
        target = replace(s, x=s.x[ix], a=s.a[ix], y=s.y[ix], event=event)
    elif action == "original":
        target = s
    else:
        raise ValueError("unknown relabelling")
    return target, lambda v: v


def cases(i):
    for j in range(3):
        yield from panel(
            seed=716739 + 3 * i + j,
            n=(1280, 4096)[i % 2],
            p=(48, 80)[(i // 2) % 2],
            order=j + 1,
            kind=("mixed", "sign", "normal")[(i + j) % 3],
            view=("dense", "raw", "noisy")[(i // 3 + j) % 3],
            measurement=(i % 4 > 1),
            imbalance=i % 2 == 0,
            law=("null", "shared", "observational", "constant", "randomized", "confounder")[
                (i + 2 * j) % 6
            ],
        )


def stats(ex, cache, model, engine):
    ok = 1
    variants = {}
    for action in ("original", "arms", "endpoint", "columns", "context"):
        study, inverse = transform(ex.study, action)
        version = replace(ex, study=study)
        _, method, digest = engine
        result = predictions(version, cache, 84, digest, method)
        ok *= int(all(result.support))
        if model is None:
            continue
        pred = combine(study, result, channel_weights(result.features, model))
        variants[action] = inverse(pred)
    if model is None:
        return
    native = variants["original"]
    variants["arm_average"] = (native + variants["arms"]) / 2.0
    variants["full_average"] = np.mean(list(variants.values())[:5], axis=0)
    unit = 1.0 if ex.study.outcome == "continuous" else 100.0
    for key, pred in variants.items():
        err = (pred - native) * unit / ex.unit
        d = err[:, 1] - err[:, 0]
        yield {
            **ex.labels,
            "action": key,
            "supported": ok,
            "arm_change": np.mean(err**2),
            "effect_change": np.mean(d**2),
            "ate_change": d.mean() ** 2,
            "max_move": np.max(abs(d)),
            **score(pred, ex),
        }


def run(a):
    engine = strategy(True)
    model = load(a.model) if a.model else None
    rows = []
    start = time.monotonic()
    for i in range(a.index, a.count, a.parts):
        folder = a.cache / f"block_{i}"
        folder.mkdir(exist_ok=True, parents=True)
        for ex in cases(i):
            rows.extend([{"population": i, **r} for r in stats(ex, folder, model, engine)])
        print(i, round(time.monotonic() - start, 2), flush=True)
    if model is None:
        return
    a.out.mkdir(parents=True, exist_ok=False)
    df = pd.DataFrame(rows)
    df.to_csv(a.out / "cases.csv", index=False)
    for view, keys in (("all", ["ot", "action"]), ("source", ["ot", "view", "action"])):
        estimates = summary(df, keys=keys)
        g = df.groupby(keys)
        metrics = ["arm_change", "effect_change", "ate_change"]
        metric = np.sqrt(g[metrics].mean())
        metric["max_move"] = g.max_move.max()
        metric["unsupported"] = g.supported.apply(lambda x: int((x == 0).sum()))
        estimates.merge(metric.reset_index(), on=keys, validate="one_to_one").to_csv(
            a.out / (view + ".csv"), index=False
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("index", type=int)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--count", type=int, default=18)
    p.add_argument("--cache", type=Path, default=Path("lab/relabel"))
    p.add_argument("--model", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if (args.model is None) != (args.out is None):
        p.error("provide both --model and --out")
    if args.model and args.parts != 1:
        p.error("use the full panel for summary")
    run(args)
