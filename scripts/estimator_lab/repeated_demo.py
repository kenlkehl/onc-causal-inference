"""Diagnose a large average-effect error in the text-only CLI illustration.

Same pretreatment language and response laws, independent patients and
assignments in each replication. The two factual comparators do not read
any simulator labels. This numerical exercise is separate from transfer.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.api import Estimator
from oci.estimator_lab.study import Study

from .confirm_models import digest
from .development import Example
from .example import examples
from .metrics import score, summary

REPEATS = 128


def features(context, query):
    return {
        "notes": [p["notes"] for p in context],
        "query_notes": [p["notes"] for p in query],
        "y": np.asarray([p["y"] for p in context], dtype=float),
        "treatment": np.asarray([p["treatment"] for p in context], dtype=float),
        "endpoint": "binary",
    }


def references(data):
    y = data["y"]
    a = data["treatment"]
    n = len(data["query_notes"])
    avg = [np.mean(y[a == k]) for k in (0, 1)]
    cells = {}
    for x, t, v in zip(data["notes"], a, y, strict=True):
        key = json.dumps(x, sort_keys=True)
        stats = cells.setdefault(key, np.zeros((2, 2)))
        stats[int(t)] += (v, 1)
    matched = []
    for q in data["query_notes"]:
        h = cells[json.dumps(q, sort_keys=True)]
        if (h[:, 1] < 1).any():
            raise ValueError("exact profile comparison unavailable")
        matched.append(h[:, 0] / h[:, 1])
    return {"mean": np.broadcast_to(avg, (n, 2)), "identical": np.asarray(matched)}


def compute(model, i):
    x, q, truth = examples(seed=9463 if i == -1 else 3267192 + i)
    obs = features(x, q)
    result = model.predict(**obs)
    estimates = {"model": np.column_stack([result["mu0"], result["mu1"]]), **references(obs)}
    # The scorer is separate. The factual model and both references above
    # must complete before the true response means are accessed.
    target = np.array([[r["mu0"], r["mu1"]] for r in truth])
    schema = Study(
        np.zeros((len(x), 1)), obs["treatment"], obs["y"], np.zeros((len(q), 1)), "binary"
    )
    ex = Example(schema, target, 1.0, {})
    labels = []
    for method, values in estimates.items():
        tau = values[:, 1] - values[:, 0]
        correct = np.sign(tau) == np.sign(target[:, 1] - target[:, 0])
        labels.append(
            dict(
                repeat=i,
                ot="binary",
                method=method,
                capture=float(correct.mean()),
                ate=float(tau.mean()),
                **score(values, ex),
            )
        )
    return labels


def analyze(f):
    if (
        len(f) != 3 * REPEATS
        or f.duplicated(["repeat", "method"]).any()
        or set(f.repeat) != set(range(REPEATS))
    ):
        raise ValueError("incomplete replicates")
    stats = summary(f, ["ot", "method"])
    attr = f.groupby("method").agg(
        estimate=("ate", "mean"), spread=("ate", "std"), sign=("capture", "mean")
    )
    attr["se"] = attr.spread / np.sqrt(REPEATS)
    attr["all_signs"] = f.assign(perfect=f.capture == 1).groupby("method").perfect.mean()
    attr[["estimate", "spread", "se"]] *= 100
    return stats.merge(attr.reset_index(), on="method", validate="one_to_one")


def run(a):
    if digest(a.bundle / "model.json") != a.frozen:
        raise ValueError("different model")
    if a.part is not None:
        if not 0 <= a.part < a.parts:
            raise ValueError("bad worker")
        m = Estimator.load(a.bundle)
        a.out.mkdir(exist_ok=True, parents=True)
        start = time.monotonic()
        for i in range(a.part, REPEATS, a.parts):
            path = a.out / f"result_{i}.json"
            prev = json.loads(path.read_text()) if path.exists() else None
            if prev is not None:
                if prev["frozen"] != a.frozen or any(r["repeat"] != i for r in prev["data"]):
                    raise ValueError("different result")
                continue
            rows = compute(m, i)
            with path.open("x") as dst:
                json.dump({"frozen": a.frozen, "data": rows}, dst, allow_nan=False)
            print(i, round(time.monotonic() - start, 1), flush=True)
        return
    vals = []
    for i in range(REPEATS):
        out = json.loads((a.out / f"result_{i}.json").read_text())
        if out["frozen"] != a.frozen:
            raise ValueError("different model weights")
        vals.extend(out["data"])
    f = pd.DataFrame(vals)
    stats = analyze(f)
    stats.to_csv(a.out / "summary.csv", index=False)
    f.to_csv(a.out / "cases.csv", index=False)
    y = f.pivot(index="repeat", columns="method", values="ate")
    delta = y.model - y.identical
    print(stats[["method", "estimate", "spread", "se", "cate", "sign", "gain"]].round(3))
    print(
        "paired mean, se, correlation, tail",
        float(delta.mean()),
        float(delta.sem()),
        float(y.model.corr(y.identical)),
        float((abs(y.model - 0.04) >= 0.035).mean()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", type=int, nargs="?")
    p.add_argument("--parts", type=int, default=4)
    p.add_argument("--bundle", type=Path, default=Path("lab/release"))
    p.add_argument("--frozen", required=True)
    p.add_argument("--out", type=Path, default=Path("lab/repeated_demo"))
    run(p.parse_args())
