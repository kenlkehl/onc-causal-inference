"""Compare fixed weight rules on the same factual stopping studies."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.network import channel_weights, load

from .shrink import inputs


def risks(g, c, w):
    w = w.reshape(len(w), 2, -1)
    m = np.einsum("bdj,bdkj->bdk", w, np.einsum("bdklj,bdl->bdkj", g, w) - 2 * c)
    return {
        "arms": m[:, 0, 0] + 0.25 * m[:, 1, 0],
        "cate": m[:, 1, 0],
        "ate": m[:, 1, 1],
        "centered": m[:, 1, 0] - m[:, 1, 1],
        "training": np.sum(m * np.array([[1.0, 0.45], [1.0, 0.8]]), axis=(1, 2)),
    }


def run(a):
    data = inputs(a.fit, a.primary, a.support)
    x = data["features"]
    ref = load(a.fit)
    models = [load(file) for file in a.model]
    if any(
        str(m["digest"]) != str(ref["digest"]) or not np.array_equal(m["names"], ref["names"])
        for m in models
    ):
        raise ValueError("incompatible models")
    values = []
    for model in models:
        w = np.stack([channel_weights(v, model) for v in x])
        values.append(risks(data["gram"], data["rhs"], w))
    idx = data["info"][:, 0]
    minority = data["info"][:, 1] * np.minimum(data["info"][:, 4], 1 - data["info"][:, 4])
    limited = np.rint(minority) < 125
    result = []
    for j, k in enumerate(["binary", "continuous", "rmst", "all"]):
        use = idx == j if j < 3 else np.ones(len(idx), bool)
        for category, take in (("all", use), ("limited", use & limited), ("ample", use & ~limited)):
            for file, model in zip(a.model[1:], values[1:], strict=True):
                row = {
                    "ot": k,
                    "group": category,
                    "count": int(take.sum()),
                    "ref": a.model[0].stem,
                    "model": file.stem,
                }
                for metric, curve in model.items():
                    diff = curve[take] - values[0][metric][take]
                    row[metric] = diff.mean()
                    row[metric + "_se"] = diff.std(ddof=1) / np.sqrt(len(diff))
                result.append(row)
    pd.DataFrame(result).to_csv(a.out, index=False, mode="x")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("fit", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("model", type=Path, nargs="+")
    p.add_argument("--primary", type=Path, default=Path("lab/broad"))
    p.add_argument("--support", type=Path, default=Path("lab/support"))
    run(p.parse_args())
