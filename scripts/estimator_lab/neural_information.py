"""Information diagnostics without changing or calibrating the predictor.

These optional scores quantify information using the answer key. They are
never inputs to neural training, the treatment estimator or its predictions.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .clean_panel import N, probes, studies
from .history import DEVELOP
from .neural_panel import REFERENCE, inputs
from .score_information import explained, gram_matrix


def collect(a):
    results = []
    probes_data = []
    for group in a.groups:
        for i in a.indices:
            for j, tag in enumerate(a.models):
                path = a.root / tag / "values"
                data = inputs(i, group, path, a.extra)
                views = list(a.views)
                if j == 0:
                    views.append(REFERENCE[group])
                for feature in views:
                    read = "reference" if feature == REFERENCE[group] else tag + "_" + feature
                    for p in probes(i, *data, [feature]):
                        probes_data.append({**p, "group": group, "reader": read})
                    x = np.column_stack([data[2][s] for s in feature.split("+")])
                    k = gram_matrix(x[:N], x[N:])
                    for ex in studies(i, reader=lambda j, data=data: data, views=(feature,)):
                        value = (ex.target[:, 1] - ex.target[:, 0]) / ex.unit
                        # Binary and continuous can have different effect scales.
                        rec = explained(k, value)
                        results.append({**ex.labels, "group": group, "reader": read, **rec})
                    print(group, DEVELOP[i], read, flush=True)
    df = pd.DataFrame(results)
    d = pd.DataFrame(probes_data)
    check = df.groupby(["cohort", "group", "ot", "law"]).variation.std()
    if check.max() > 1.0e-7 or df.duplicated(["group", "reader", "cohort", "law", "ot"]).any():
        raise ValueError("different targets")
    a.out.mkdir(exist_ok=False, parents=True)
    d.to_csv(a.out / "measures.csv", index=False)
    df.to_csv(a.out / "information.csv", index=False)
    for name, extra in [("overall", []), ("by_law", ["law"]), ("by_cancer", ["cohort"])]:
        keys = ["group", "reader", "ot", *extra]
        sums = df.groupby(keys)[["variation", "improvement"]].sum()
        sums["gain"] = 100 * sums.improvement / sums.variation.where(sums.variation > 1.0e-10)
        sums.reset_index().pivot(
            index=[k for k in keys if k != "ot"], columns="ot", values="gain"
        ).to_csv(a.out / (name + ".csv"))
    d.groupby(["group", "reader", "generic"])[["r2", "corr"]].mean().to_csv(a.out / "decoding.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int, choices=range(6))
    p.add_argument("--groups", nargs="+", choices=list(REFERENCE), default=list(REFERENCE))
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--root", type=Path, default=Path("lab/neural"))
    p.add_argument("--views", nargs="+", default=["pooled", "projected"])
    p.add_argument("--extra", type=Path)
    collect(p.parse_args())
