"""Factual study tests of unlabeled features learned from local vocabulary.

Feature preparation uses precomputed word counts and encodings. Disease
and outcome labels are loaded only in the second step for evaluation.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.lexical_axes import fit_lexical
from oci.estimator_lab.phrases import Background

from .clean_inputs import read as clean
from .clean_panel import N, probes
from .clean_panel import studies as make
from .history import DEVELOP
from .metrics import long, summary
from .remainder_panel import remainder
from .residual_counts import read

ADDED = ("remaining+additional", "large+pairs+visits+local")
VIEWS = ("remaining", "large+pairs+visits", *ADDED)


def add(x, keys, ref, values):
    prior = (ref.count[keys] + 1.0) / (ref.size + 2.0)
    basis = fit_lexical(x[:N], keys, prior, values[:N])
    if basis is None:
        raise ValueError("no new coordinates for these documents")
    a = basis.project(x, keys, values)
    if not np.isfinite(a).all():
        raise ValueError("invalid axes")
    return a


def learn(i, base=Path("lab")):
    key = DEVELOP[i]
    ref = Background.load(base / "local/base.npz")
    om = base / "lexical"
    om.mkdir(parents=True, exist_ok=True)
    out = om / f"{i}.npz"
    if out.exists():
        raise FileExistsError(out)
    data = {}
    with np.load(base / "remainder" / (key + ".npz")) as f:
        data["rows"] = f["rows"]
        x, keys, n, rows, intact = read(base / "residual_counts" / f"{i}.npz")
        if intact or n != N:
            raise ValueError("incorrect input")
        np.testing.assert_array_equal(rows, data["rows"])
        data["additional"] = add(x, keys, ref, f["x"])
    rid, d = clean(base / "clean", key, models=base / "history")
    np.testing.assert_array_equal(rid, rows)
    x, keys, n, rows, intact = read(base / "intact_counts" / f"{i}.npz")
    np.testing.assert_array_equal(rid, rows)
    if not intact or n != N:
        raise ValueError("incorrect input")
    inputs = np.column_stack([d["scale128_words_logcosh"], d["pairs"], d["visits"]])
    data["local"] = add(x, keys, ref, inputs)
    with out.open("xb") as z:
        np.savez(z, **data)
    print(key, data["additional"].shape, data["local"].shape, flush=True)


def read_features(i):
    x, names, z = remainder(i)
    with np.load(Path("lab/lexical") / f"{i}.npz") as f:
        with np.load(Path("lab/remainder") / (DEVELOP[i] + ".npz")) as r:
            np.testing.assert_array_equal(r["rows"], f["rows"])
        z.update({k: f[k] for k in ("additional", "local")})
    return x, names, z


def studies(i):
    yield from make(i, ADDED, reader=read_features)


def diagnose(indices, out):
    rows = []
    for i in indices:
        x, names, z = read_features(i)
        for row in probes(i, x, names, z, VIEWS):
            rows.append({**row, "design": int(i < 2)})
    d = pd.DataFrame(rows)
    d.to_csv(out, index=False, mode="x")
    print(d.groupby(["design", "generic", "view"])[["r2", "corr"]].mean().round(3).to_string())


def analyze(method, folder, tag="full"):
    root = Path("lab")
    frames = []
    for panel in ("clean", "remainder", "lexical"):
        directory = root / f"{panel}_b{tag}"
        df = long([directory / f"block_{i}.jsonl" for i in range(6)])
        frames.append(df[(df.method == method) & df.view.isin(VIEWS)])
    d = pd.concat(frames, ignore_index=True)
    k = ["cohort", "ot", "law"]
    if len(d) != 4 * 6 * 15 or d.duplicated(k + ["view"]).any() or d.groupby(k).size().min() != 4:
        raise ValueError("unpaired studies")
    np.testing.assert_allclose(d.groupby(k).dvar.std(), 0, atol=1e-8)
    d["design"] = d.cohort.isin(DEVELOP[:2]).astype(int)
    d["disease"] = d.law.isin(["new", "mixed"]).astype(int)
    folder.mkdir(exist_ok=False, parents=True)
    for file, extra in [
        ("overall", []),
        ("split", ["design"]),
        ("role", ["disease"]),
        ("each", ["design", "disease"]),
        ("case", ["cohort", "law"]),
    ]:
        summary(d, keys=["ot", "view", *extra]).to_csv(folder / (file + ".csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("indices", type=int, nargs="*", choices=range(6))
    p.add_argument("--diagnose", type=Path)
    p.add_argument("--model")
    p.add_argument("--tag", default="full")
    p.add_argument("--out", type=Path, default=Path("lab/lexical_scores"))
    a = p.parse_args()
    if a.diagnose:
        diagnose(a.indices or range(6), a.diagnose)
    elif a.model:
        analyze(a.model, a.out, a.tag)
    else:
        for i in a.indices:
            learn(i)
