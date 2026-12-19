"""Paired comparisons of estimating a distributed contrast function.

No truth, study names or grouping by law in the fit routine. Groups record
only the requested input source per measured or learned coordinate.
"""

import argparse
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab import adaptive, network
from oci.estimator_lab.adjustment import crossfit
from oci.estimator_lab.candidates import make_library
from oci.estimator_lab.orthogonal import regress

from . import contrast_kernel as ck
from . import open_studies, public_inputs
from .development import Example
from .metrics import score, summary


def context(study, model, groups):
    n = study.n
    full = replace(study, query=np.vstack([study.x, study.query]))
    b = adaptive.candidates(full)
    if not all(b.support):
        raise ValueError("unsupported follow-up")
    weights = network.channel_weights(b.features, model)
    base = network.combine(full, b, weights)
    y, support, _ = adaptive._signal(study)
    if not all(support):
        raise ValueError("unsupported follow-up")
    residuals = crossfit(study, y)
    terms = make_library(study, y, order=2, limit=24)
    e = regress(terms.terms, study.a, terms.prior, group=terms.block).clip(0.035, 0.965)
    propensity = np.r_[residuals.assignment, e]
    predictions = {"locked": base[n:]}
    details = {"locked": {"log_bf": 0.0, "size": 0.0, "fraction": 0.0}}
    for kind, part in ck.estimate(study, residuals, groups).items():
        if not np.isfinite(part.log_ratio):
            raise ValueError("non-finite evidence")
        opts = [("", {})]
        if kind in ("source", "dense_source"):
            opts.extend(
                [
                    ("_tempered", {"exponent": 0.5}),
                    ("_preserve", {"assignment": propensity}),
                    ("_only", {"odds": 1.0e90}),
                ]
            )
        for extra, settings in opts:
            name = kind + extra
            result, prob = ck.update(study, base, part, **settings)
            predictions[name] = result[n:]
            details[name] = {"log_bf": part.log_ratio, "size": part.size, "fraction": prob}
    return predictions, details


def identification(a):
    files = [Path(ck.__file__), Path(__file__), a.bundle / "model.json"]
    return hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()


def report(a):
    rows = []
    for i in range(37):
        data = json.loads((a.out / f"case_{i}.json").read_text())
        if (
            data["code"] != identification(a)
            or data["bundle"] != a.frozen
            or len(data["results"]) != 12
        ):
            raise ValueError("incomplete or changed estimator")
        rows.extend(data["results"])
    df = pd.DataFrame(rows)
    if df.duplicated(["index", "method"]).any():
        raise ValueError("duplicate comparison")
    df.to_csv(a.out / "all.csv", index=False)
    for name, extra in [
        ("overall", []),
        ("by_modality", ["modality"]),
        ("by_history", ["history"]),
    ]:
        keys = ["ot", "method", *extra]
        summary(df, keys).merge(
            df.groupby(keys, as_index=False)[["fraction", "log_bf", "size"]].mean(), on=keys
        ).to_csv(a.out / (name + ".csv"), index=False)
    print(
        summary(df, ["ot", "method"])[
            ["ot", "method", "cases", "cate", "avg", "arm", "cal", "gain"]
        ]
        .round(3)
        .to_string(index=False)
    )


def run(a):
    if open_studies.digest(a.bundle / "model.json") != a.frozen:
        raise ValueError("wrong treatment predictor")
    if a.part is None:
        return report(a)
    a.out.mkdir(exist_ok=True, parents=True)
    if not 0 <= a.part < a.parts:
        raise ValueError("unknown part")
    suite = open_studies.source(a.source)
    model = network.load(a.bundle / "regression.npz")
    version = identification(a)
    prior = pd.read_csv(a.scores / "moments.csv")
    start = time.monotonic()
    for i in (list(range(29, 35)) + list(range(29)) + [35, 36])[a.part :: a.parts]:
        dst = a.out / f"case_{i}.json"
        if dst.exists():
            if json.loads(dst.read_text())["code"] != version:
                raise ValueError("different settings")
            continue
        x, g, h = public_inputs.load(a.data / f"public_{i}.npz", a.frozen)
        preds, info = context(x, model, g)
        obs, truth = suite.build_tier1_study(suite.get_tier1_specs("full_dev")[i])
        if obs.input_digest() != h:
            raise ValueError("different observations")
        unit = 1.0 if x.outcome == "binary" else x.y.std()
        ex = Example(x, np.column_stack([truth.mu0_q, truth.mu1_q]), unit, {})
        rows = [
            dict(
                index=i,
                study=truth.study_id,
                ot=x.outcome,
                method=k,
                modality=truth.modality,
                history=bool((g > 0).any()),
                **info[k],
                **score(pred, ex),
            )
            for k, pred in preds.items()
        ]
        locked = prior[(prior["index"] == i) & (prior.method == "all")].iloc[0]
        for key in ("dmse", "dcmse", "dave", "ccalsq", "tcalsq", "cmse", "tmse"):
            np.testing.assert_allclose(rows[0][key], locked[key], rtol=1.0e-5, atol=1.0e-7)
        tmp = dst.with_suffix(".partial")
        tmp.write_text(
            json.dumps(
                {"results": rows, "code": version, "bundle": a.frozen},
                allow_nan=False,
                default=lambda v: v.item(),
            )
        )
        tmp.replace(dst)
        print(i, round(info["source"]["log_bf"], 2), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", type=int, nargs="?")
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--bundle", type=Path, default=Path("lab/release"))
    p.add_argument("--scores", type=Path, default=Path("lab/other/results"))
    p.add_argument("--data", type=Path, default=Path("lab/factual_public"))
    p.add_argument("--source", type=Path, default=Path("lab/other/benchmarks"))
    p.add_argument("--out", type=Path, default=Path("lab/kernel_public"))
    p.add_argument("--frozen", required=True)
    run(p.parse_args())
