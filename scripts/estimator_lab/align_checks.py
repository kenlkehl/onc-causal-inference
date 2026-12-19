"""Repeated examples and public comparisons of population calibration."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.api import Estimator

from . import align_means, open_studies, public_inputs
from .development import Example
from .metrics import score, summary
from .repeated_demo import examples, features, references


def cases(a, i, reader, suite):
    if a.panel == "demo":
        context, query, _ = examples(seed=3267192 + i)
        data = features(context, query)
        x, _ = reader.study(**data)
        vals, diag = align_means.estimates(x, reader.model)
        vals.update(references(data))
        _, _, truth = examples(seed=3267192 + i)
        target = np.array([[r["mu0"], r["mu1"]] for r in truth])
        unit = 1.0
        info = {"study": i, "panel": "demo", "division": "first" if i < 128 else "new"}
    elif a.panel == "public":
        x, _, digest = public_inputs.load(a.data / f"public_{i}.npz", a.frozen)
        vals, diag = align_means.estimates(x, reader.model)
        observed, truth = suite.build_tier1_study(suite.get_tier1_specs("full_dev")[i])
        if observed.input_digest() != digest:
            raise ValueError("changed observations")
        target = np.column_stack([truth.mu0_q, truth.mu1_q])
        unit = 1.0 if x.outcome == "binary" else x.y.std()
        info = {"study": i, "panel": "public", "division": truth.modality}
    else:
        raise ValueError("unknown test")
    ex = Example(x, target, unit, {})
    rows = []
    for name, v in vals.items():
        t = v[:, 1] - v[:, 0]
        rows.append(
            {
                **info,
                "ot": x.outcome,
                "method": name,
                **diag,
                **score(v, ex),
                "estimate": t.mean() / unit,
                "truth": np.mean(target[:, 1] - target[:, 0]) / unit,
                "sign": np.mean(np.sign(t) == np.sign(target[:, 1] - target[:, 0])),
            }
        )
    return rows


def run(a):
    if open_studies.digest(a.bundle / "model.json") != a.frozen:
        raise ValueError("unexpected reader")
    path = a.out / a.panel
    path.mkdir(parents=True, exist_ok=True)
    seen = range(37 if a.panel == "public" else 192)
    if a.part is not None:
        if not 0 <= a.part < a.parts:
            raise ValueError("bad slice")
        start = time.monotonic()
        reader = Estimator.load(a.bundle)
        suite = open_studies.source(a.source) if a.panel == "public" else None
        for i in seen[a.part :: a.parts]:
            file = path / f"{i}.json"
            if file.exists():
                continue
            rows = cases(a, i, reader, suite)
            tmp = file.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(
                    {"bundle": a.frozen, "results": rows},
                    allow_nan=False,
                    default=lambda x: x.item(),
                )
            )
            tmp.replace(file)
            if i % (5 * a.parts) < a.parts:
                print(i, round(time.monotonic() - start, 1), flush=True)
        return
    all_rows = []
    for i in seen:
        data = json.loads((path / f"{i}.json").read_text())
        if data["bundle"] != a.frozen:
            raise ValueError("different fit")
        all_rows.extend(data["results"])
    df = pd.DataFrame(all_rows)
    if df.duplicated(["method", "study"]).any():
        raise ValueError("duplicated record")
    df.to_csv(path / "cases.csv", index=False)
    for name, groups in [
        ("overall", ["ot", "method"]),
        ("by_source", ["ot", "method", "division"]),
    ]:
        out = summary(df, groups)
        d = (
            df.groupby(groups)
            .agg(
                estimate=("estimate", "mean"),
                truth=("truth", "mean"),
                sign=("sign", "mean"),
                repeats=("study", "size"),
                sd_estimate=("estimate", "std"),
            )
            .reset_index()
        )
        out.merge(d, on=groups).to_csv(path / (name + ".csv"), index=False)
    show = summary(df, ["ot", "method"])
    print(
        show[["ot", "method", "cases", "cate", "avg", "bias", "arm", "gain"]]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", nargs="?", type=int)
    p.add_argument("--frozen", required=True)
    p.add_argument("--panel", choices=("demo", "public"), default="demo")
    p.add_argument("--parts", type=int, default=2)
    p.add_argument("--data", type=Path, default=Path("lab/factual_public"))
    p.add_argument("--out", type=Path, default=Path("lab/alignment"))
    p.add_argument("--source", type=Path, default=Path("lab/other/benchmarks"))
    p.add_argument("--bundle", type=Path, default=Path("lab/release"))
    run(p.parse_args())
