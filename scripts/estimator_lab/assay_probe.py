"""Diagnostic of previously unseen quantitative chart features.

Evaluate how well the features can predict the recorded summaries.
Never used to fit the treatment model.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.quantities import Quantities, extract

from .assay import make
from .chart_probe import evaluate


def observations(idx, view, x, values, n):
    count, p, _d = values.shape
    names = [f"{i}_{j}" for i in range(p) for j in ("level", "change", "curve")]
    for row in evaluate(x, values.reshape(count, -1), names, n):
        yield dict(population=idx, representation=view, summary=row["name"].split("_")[1], **row)


def run(a):
    out = []
    start = time.monotonic()
    for i in a.indices:
        s = make(i, a.context + a.query)
        v = s.measurements()
        for mode in a.modes:
            rows = [extract(s.notes(k, mode=mode), phrases=a.phrases) for k in range(a.context)]
            fitter, x = Quantities.learn(rows, phrases=a.phrases)
            print(i, mode, "dimensions", x.shape[1], round(time.monotonic() - start, 1), flush=True)
            if not x.shape[1]:
                continue
            for other in dict.fromkeys([mode, *a.changed]):
                y = fitter.transform([s.notes(k + a.context, mode=other) for k in range(a.query)])
                z = np.vstack([x, y])
                view = mode + "-" + other
                out.extend(observations(i, view, z, v, a.context))
    d = pd.DataFrame(out)
    d.to_csv(a.out, mode="x", index=False)
    print(d.groupby(["representation", "summary"])[["r2", "corr"]].mean().round(3).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int)
    p.add_argument("--context", default=1152, type=int)
    p.add_argument("--query", default=320, type=int)
    p.add_argument("--modes", nargs="+", default=["near", "alternating", "around", "away"])
    p.add_argument("--changed", nargs="*", default=["away"])
    p.add_argument("--phrases", action="store_true")
    run(p.parse_args())
