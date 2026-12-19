"""Fit and compare factual within-study adjustments on a public development set."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab import network

from . import contrast_kernel as ck
from . import contrast_validation as cv
from . import open_studies, public_inputs
from .development import Example
from .metrics import score, summary


def identity(a):
    return hashlib.sha256(
        Path(ck.__file__).read_bytes()
        + Path(cv.__file__).read_bytes()
        + Path(__file__).read_bytes()
        + a.frozen.encode()
    ).hexdigest()


def run(a):
    if open_studies.digest(a.bundle / "model.json") != a.frozen:
        raise ValueError("different predictor")
    digest = identity(a)
    a.out.mkdir(exist_ok=True, parents=True)
    if a.part is None:
        rows = []
        for i in range(37):
            entry = json.loads((a.out / f"case_{i}.json").read_text())
            if entry["version"] != digest or len(entry["results"]) != 7:
                raise ValueError("wrong comparison")
            rows.extend(entry["results"])
        df = pd.DataFrame(rows)
        if df.duplicated(["method", "index"]).any():
            raise ValueError("duplicate study")
        df.to_csv(a.out / "cases.csv", index=False)
        for name, extra in [
            ("overall", []),
            ("by_modality", ["modality"]),
            ("by_history", ["history"]),
        ]:
            keys = ["ot", "method", *extra]
            out = summary(df, keys).merge(
                df.groupby(keys, as_index=False)[["original", "challenger"]].mean(), on=keys
            )
            out.to_csv(a.out / (name + ".csv"), index=False)
        return
    if not 0 <= a.part < a.parts:
        raise ValueError("invalid slice")
    suite = open_studies.source(a.source)
    model = network.load(a.bundle / "regression.npz")
    reference = pd.read_csv(a.scores / "moments.csv")
    start = time.monotonic()
    order = list(range(29, 35)) + list(range(29)) + [35, 36]
    for i in order[a.part :: a.parts]:
        file = a.out / f"case_{i}.json"
        if file.exists():
            if json.loads(file.read_text())["version"] != digest:
                raise ValueError("changed estimator")
            continue
        x, g, h = public_inputs.load(a.data / f"public_{i}.npz", a.frozen)
        fit = cv.gather(x, model, g)
        preds = list(cv.predict(x, fit))
        obs, truth = suite.build_tier1_study(suite.get_tier1_specs("full_dev")[i])
        if h != obs.input_digest():
            raise ValueError("changed observations")
        unit = 1.0 if x.outcome == "binary" else x.y.std()
        ex = Example(x, np.column_stack([truth.mu0_q, truth.mu1_q]), unit, {})
        scores = [
            dict(
                index=i,
                study=truth.study_id,
                ot=x.outcome,
                method=name,
                modality=truth.modality,
                history=bool((g > 0).any()),
                original=w[0],
                challenger=w[1],
                **score(arms, ex),
            )
            for name, arms, w in preds
        ]
        base = reference[(reference["index"] == i) & (reference.method == "all")].iloc[0]
        for key in ("dmse", "dcmse", "dave", "ccalsq", "tcalsq", "cmse", "tmse"):
            np.testing.assert_allclose(scores[0][key], base[key], rtol=1.0e-5, atol=1.0e-7)
        tmp = file.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {"version": digest, "results": scores}, allow_nan=False, default=lambda a: a.item()
            )
        )
        tmp.replace(file)
        print(i, round(scores[2]["challenger"], 2), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", type=int, nargs="?")
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--bundle", type=Path, default=Path("lab/release"))
    p.add_argument("--scores", type=Path, default=Path("lab/other/results"))
    p.add_argument("--data", type=Path, default=Path("lab/factual_public"))
    p.add_argument("--source", type=Path, default=Path("lab/other/benchmarks"))
    p.add_argument("--out", type=Path, default=Path("lab/cv_public"))
    p.add_argument("--frozen", required=True)
    run(p.parse_args())
