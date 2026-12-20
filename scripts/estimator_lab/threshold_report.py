"""Aggregate paired threshold replays and separate null from heterogeneous effects."""

import json

import numpy as np
import pandas as pd

from . import metrics
from . import product_report as control
from . import threshold_trials as run


def collect(a):
    run.protocol(a)
    rows = []
    for n in run.base.CONTEXT:
        for i in range(run.sim.NUM):
            saved = json.loads(run.name(a.out, n, i).read_text())
            run.validate(saved, run.header(a.frozen, n, i), run.reference(a, i, n))
            for law, c in saved["cases"].items():
                for method, score in c["values"].items():
                    power = (
                        {}
                        if method == "median"
                        else {
                            "prob" + str(j): x
                            for j, x in enumerate(
                                c["mass"]["first" if method == "cut" else "second"]
                            )
                        }
                    )
                    rows.append(
                        {
                            "n": n,
                            "method": method,
                            "category": control.category(law),
                            "ot": "binary",
                            **c["tag"],
                            **score,
                            **power,
                        }
                    )
    d = pd.DataFrame(rows)
    if d.duplicated(["law", "seed", "method", "n"]).any():
        raise ValueError("repeated trial")
    return d


def resample(d, key):
    rows = []
    mass = np.vstack([np.ones(run.sim.NUM), control.boot_counts()]) / run.sim.NUM
    for (n, label), sub in d.groupby(["n", key]):
        scores = {
            method: control.resample(g, mass) for method, g in sub.groupby("method")
        }
        for method, ref in [("cut", "median"), ("second", "cut"), ("second", "median")]:
            for metric, z in scores[method].items():
                v = z - scores[ref][metric]
                lo, hi = np.quantile(v[1:], [0.025, 0.975])
                rows.append(
                    {
                        "n": n,
                        key: label,
                        "method": method,
                        "base": ref,
                        "metric": metric,
                        "change": v[0],
                        "lo": lo,
                        "hi": hi,
                    }
                )
    return pd.DataFrame(rows)


def main(a):
    if not a.frozen:
        raise ValueError("frozen comparison required")
    d = collect(a)
    out = a.out / "summary"
    out.mkdir(exist_ok=True)

    def emit(k, frame):
        frame.to_csv(out / (k + ".csv"), index=False)
        print(k, len(frame), flush=True)

    for k, keys in [
        ("overall", []),
        ("category", ["category"]),
        ("law", ["law"]),
        ("strength", ["law", "band"]),
    ]:
        emit(k, metrics.summary(d, ["n", "method", *keys]))
    emit("paired", resample(d, "category"))
    emit("paired_law", resample(d, "law"))
    emit(
        "order",
        d[d.method != "median"]
        .groupby(["n", "method", "law", "band"], as_index=False)[
            ["prob0", "prob1", "prob2", "prob3"]
        ]
        .mean(),
    )


if __name__ == "__main__":
    main(run.parser().parse_args())
