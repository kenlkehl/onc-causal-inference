"""Analyses of grouped word evidence in development studies."""

import argparse
from pathlib import Path

import numpy as np

from oci.estimator_lab.incidence import Incidence

from .hints import alignment
from .history import DEVELOP
from .mixed_inputs import N, added


def select(d, rule, count):
    bg = (d["ref"] + 1.0) / (float(d["size"]) + 2.0)
    p = d["x"].mean(0)
    if rule.startswith("weight"):
        return np.arange(min(count, len(p)))
    if rule == "quality":
        merit = d["quality"]
    elif rule == "log":
        merit = np.log(p / bg) * np.sqrt(p * (1.0 - p))
    elif rule == "unique":
        merit = np.maximum(np.log(p / bg), 0.0) * (1.0 - d["repeated"]) ** 0.7
    else:
        raise ValueError(rule)
    return np.argsort(-merit, kind="stable")[:count]


def run(a):
    conf = np.load(a.source / (DEVELOP[a.i] + "_combined.npz"))
    data = {k: conf[k] for k in conf.files}
    gold = added(a.i)
    for rule in a.rules:
        for count in a.widths:
            ix = select(data, rule, count)
            x = data["x"][:, ix].astype(float)
            q = data["q"][:, ix].astype(float)
            if rule.startswith("weight"):
                from oci.estimator_lab.enrichment import fit

                model = fit(
                    x, (data["ref"][ix] + 1.0) / (data["size"] + 2.0), power=float(rule[6:])
                )
            else:
                model = Incidence.fit(x, method="categorical")
            results = model.transform(np.vstack([x, q]))
            v = alignment(gold.mean, results, N) ** 2
            print(rule, count, results.shape[1], round(v.mean(), 3), np.round(v, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("i", type=int)
    p.add_argument("--source", type=Path, default=Path("lab/enrichment"))
    p.add_argument("--rules", nargs="+", default=["quality", "log"])
    p.add_argument("--widths", type=int, nargs="+", default=[384, 768])
    run(p.parse_args())
