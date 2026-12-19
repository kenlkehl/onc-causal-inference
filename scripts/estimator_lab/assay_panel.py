"""Test serial assay discoveries in entire synthetic clinical histories.

Measure transfer either to a new chart layout or to more variable
wording throughout. Reference columns are provided only to a comparator.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.api import Estimator
from oci.estimator_lab.study import Study

from .assay import cases, make
from .assay_probe import observations
from .clean_panel import N
from .coverage import remove_summary
from .development import Example
from .discovery_inputs import selection
from .history import DEVELOP, cohorts
from .metrics import long, summary
from .text_inputs import read_records

VIEWS = ("text", "numeric", "expanded", "recorded")


def scenario(i):
    return make(1000 + i, N + 512)


def modes(i):
    # Phrasing common to all cohorts changes for every new patient.
    return ("near" if i % 2 == 0 else "alternating"), "away"


def digest(s):
    h = hashlib.sha256(s.observed.tobytes())
    h.update(s.day.tobytes())
    h.update(s.order.tobytes())
    h.update(s.style.tobytes())
    h.update(" ".join(s.identifier).encode())
    return h.hexdigest()


def inputs(i, a, model):
    key = DEVELOP[i]
    start = time.monotonic()
    output = a.data / f"{i}.npz"
    if output.exists():
        raise FileExistsError(output)
    _, _, _, groups = cohorts(a.root)
    ids = selection(groups[key], i)
    records = json.loads((a.root / "train/patient_ids.json").read_text())
    notes = {j: remove_summary(r) for j, r in read_records(a.corpus, key, records, ids)}
    panels = scenario(i)
    left, right = modes(i)
    histories = []
    for k, row in enumerate(ids):
        extra = panels.notes(k, mode=left if k < N else right)
        histories.append(sorted([*notes[row], *extra], key=lambda x: x["day_from_index"]))
    print(key, "reading", round(time.monotonic() - start, 1), flush=True)
    ctx, query, stats = model.reader.read(histories[:N], histories[N:])
    v = stats["numeric_columns"]
    if v < 1:
        raise ValueError("no quantitative observations")
    print(key, "encoded", v, round(time.monotonic() - start, 1), flush=True)
    z = np.vstack([ctx, query])
    tmp = output.with_suffix(".tmp")
    with tmp.open("xb") as f:
        np.savez(f, x=z, numeric=v, sha=digest(panels), modes=modes(i), ids=ids)
    tmp.replace(output)


def read(i, source=Path("lab/serial")):
    sim = scenario(i)
    key = DEVELOP[i]
    with np.load(source / f"{i}.npz", allow_pickle=False) as f:
        if digest(sim) != str(f["sha"]) or tuple(f["modes"]) != modes(i):
            raise ValueError("changed numeric panel")
        _, _, _, groups = cohorts(Path("lab/rich_arrays"))
        np.testing.assert_array_equal(selection(groups[key], i), f["ids"])
        z = f["x"]
        v = int(f["numeric"])
        if v < 1 or v >= z.shape[1] or len(z) != N + 512:
            raise ValueError("wrong serial measurements")
    values = sim.measurements()
    return {
        "text": z[:, :-v],
        "numeric": z[:, -v:],
        "expanded": z,
        "recorded": values.reshape(len(z), -1),
    }, values


def studies(i):
    views, measured = read(i)
    for ot, law, arm, y, event, horizon, truth, unit in cases(1000 + i, measured, N):
        for key, x in views.items():
            s = Study(x[:N], arm, y, x[N:], ot, event, horizon)
            labels = {
                "seed": i,
                "n": s.n,
                "p": x.shape[1],
                "ot": ot,
                "law": law,
                "view": key,
                "cohort": DEVELOP[i],
                "layout": modes(i)[0],
            }
            yield Example(s, truth, unit, labels)


def diagnose(a):
    rows = []
    for i in a.indices:
        d, v = read(i, a.data)
        for key in VIEWS[:-1]:
            rows.extend(observations(i, key, d[key], v, N))
    f = pd.DataFrame(rows)
    f.to_csv(a.diagnose, index=False, mode="x")
    print(f.groupby(["representation", "summary"])[["r2", "corr"]].mean().round(3).to_string())


def analyze(a):
    d = long([a.scores / f"block_{i}.jsonl" for i in a.indices])
    g = d[d.method == a.model].copy()
    if len(g) != len(a.indices) * 4 * 21 or g.duplicated(["cohort", "law", "ot", "view"]).any():
        raise ValueError("missing or duplicated experiments")
    g["order"] = g.law.map(
        {"null": 0, "constant": 0, "level": 1, "change": 1, "curve": 1, "pair": 2, "triple": 3}
    )
    np.testing.assert_allclose(g.groupby(["ot", "law", "cohort"]).dvar.std(), 0, atol=1e-8)
    a.out.mkdir(exist_ok=False, parents=True)
    for name, extra in [
        ("overall", []),
        ("order", ["order"]),
        ("terms", ["law"]),
        ("wording", ["layout"]),
        ("population", ["cohort"]),
    ]:
        summary(g, keys=["ot", "view", *extra]).to_csv(a.out / (name + ".csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("indices", type=int, nargs="+", choices=range(6))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--corpus", type=Path, default=Path("lab/text"))
    p.add_argument("--data", type=Path, default=Path("lab/serial"))
    p.add_argument("--bundle", type=Path)
    p.add_argument("--diagnose", type=Path)
    p.add_argument("--model")
    p.add_argument("--scores", type=Path, default=Path("lab/serial_bfull"))
    p.add_argument("--out", type=Path, default=Path("lab/serial_results"))
    a = p.parse_args()
    if a.diagnose:
        diagnose(a)
    elif a.model:
        analyze(a)
    elif a.bundle:
        model = Estimator.load(a.bundle).with_quantities()
        a.data.mkdir(parents=True, exist_ok=True)
        for i in a.indices:
            inputs(i, a, model)
    else:
        p.error("provide --bundle, --diagnose or --model")
