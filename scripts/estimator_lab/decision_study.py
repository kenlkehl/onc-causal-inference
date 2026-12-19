"""A new sample for the source-sensitive correction, independent of the first pilot."""

import argparse
import time
import warnings
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from . import decision_views
from .proxy_study import histories, metrics, response, summarize


def cases(seed, patients=(4096, 20000), traits=(1, 2, 3)):
    for n, d in product(patients, traits):
        for kind in ("fresh", "partial"):
            states, z, first, cond, pair, query, k, r = histories(seed, n, d, kind)
            scenarios = (0.0, 0.5, 1.0) if kind == "fresh" else (0.5,)
            for weight in scenarios:
                selector = weight * first + (1.0 - weight) * states[z]
                for law, endpoint in product(
                    ("zero", "constant", "interaction"), ("binary", "continuous", "rmst")
                ):
                    assign, y, event, horizon, truth, unseen, unit = response(
                        seed, n, d, "recorded", law, endpoint, states, z, selector, cond
                    )
                    estimates = decision_views.predict(
                        pair, k, query, assign, y, endpoint=endpoint, event=event, horizon=horizon
                    )
                    for method, arr in estimates.items():
                        yield dict(
                            seed=seed,
                            n=n,
                            d=d,
                            case=kind,
                            weight=weight,
                            law=law,
                            outcome=endpoint,
                            method=method,
                            groups=k,
                            axes=r,
                            steps=0,
                            **metrics(truth / unit, arr / unit, unseen / unit),
                        )


def report(folder, out):
    df = pd.concat([pd.read_csv(f) for f in sorted(folder.glob("trial_*.csv"))])
    keys = ["n", "d", "case", "weight", "outcome", "law", "method"]
    if (
        len(df) != 64 * 864
        or set(df.seed) != set(range(2000, 2064))
        or df.duplicated(keys + ["seed"]).any()
    ):
        raise ValueError("incomplete source study")
    out.mkdir(exist_ok=True, parents=True)
    summarize(df, keys).to_csv(out / "decisions.csv", index=False)
    summarize(df, [k for k in keys if k != "law"]).to_csv(out / "decision_pooled.csv", index=False)


def run(a):
    if a.summary:
        report(a.root, a.summary)
        return
    if not 0 <= a.part < a.parts or a.seeds < 1:
        raise ValueError("invalid partition")
    a.root.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    for seed in range(a.start + a.part, a.start + a.seeds, a.parts):
        path = a.root / f"trial_{seed}.csv"
        if path.exists():
            raise FileExistsError(path)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            df = pd.DataFrame(list(cases(seed)))
        if not np.isfinite(df.select_dtypes("number")).all().all():
            raise ArithmeticError("invalid scores")
        temp = path.with_suffix(".tmp")
        df.to_csv(temp, index=False)
        temp.replace(path)
        print(seed, len(df), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", type=int)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--start", type=int, default=2000)
    p.add_argument("--seeds", type=int, default=64)
    p.add_argument("--root", type=Path, default=Path("lab/decisions"))
    p.add_argument("--summary", type=Path)
    run(p.parse_args())
