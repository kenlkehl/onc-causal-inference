"""Paired factual model selection on new draws of a public development generator.

Reuse only the four public source files checked by open_studies. A shared
seed in the original suite stays shared within a repetition. The original
sizes, formulas and covariate availability are unchanged.
"""

import argparse
import hashlib
import json
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.api import Estimator

from . import contrast_kernel, contrast_validation, open_studies, public_inputs
from .development import Example
from .metrics import score, summary

REPEATS = 12
PRIMARY = "blend"
NAMES = ("locked", "alternative", "blend", "blend_full", "slope", "joint", "joint_full")


def renew(base, k):
    if k not in range(REPEATS) or not 0 <= base.seed < 1000000:
        raise ValueError("unexpected trial or repetition")
    return replace(base, seed=527000000 + 1000000 * k + base.seed)


def version(a):
    files = [
        Path(m.__file__)
        for m in (contrast_kernel, contrast_validation, open_studies, public_inputs)
    ]
    files.append(Path(__file__))
    return hashlib.sha256(b"".join(p.read_bytes() for p in files) + a.frozen.encode()).hexdigest()


def evaluate(model, suite, spec, rep, i):
    observed = suite.build_tier1_study(spec)[0]
    observed.validate()
    before = observed.input_digest()
    study, group = public_inputs.observed(observed, model)
    results = contrast_validation.gather(study, model.model, group)
    predictions = list(contrast_validation.predict(study, results))
    if tuple(k for k, p, w in predictions) != NAMES:
        raise ValueError("unexpected study estimators")
    # Commit to each complete two-arm estimate before receiving labels.
    digests = {
        name: hashlib.sha256(np.asarray(arms, dtype="<f8").tobytes()).hexdigest()
        for name, arms, _ in predictions
    }
    observed2, truth = suite.build_tier1_study(spec)
    if before != observed.input_digest() or before != observed2.input_digest():
        raise ValueError("different observations")
    expected = np.column_stack([truth.mu0_q, truth.mu1_q])
    np.testing.assert_allclose(
        expected[:, 1] - expected[:, 0], truth.cate_q, rtol=1.0e-6, atol=1.0e-6
    )
    unit = 1.0 if study.outcome == "binary" else float(study.y.std())
    ex = Example(study, expected, unit, {})
    return [
        dict(
            rep=rep,
            index=i,
            study=truth.study_id,
            ot=study.outcome,
            method=name,
            history=bool((group > 0).any()),
            modality=truth.modality,
            n=study.n,
            m=len(arms),
            source=before,
            prediction=digests[name],
            original=w[0],
            challenger=w[1],
            **score(arms, ex),
        )
        for name, arms, w in predictions
    ]


def estimate(table):
    """Pair the same studies inside each replicate and resample repetitions."""
    base = table[table.method == "locked"]
    other = table[table.method == PRIMARY]
    keys = ["rep", "index", "source"]
    if not base.set_index(keys).sort_index().index.equals(other.set_index(keys).sort_index().index):
        raise ValueError("unpaired studies")
    rng = np.random.default_rng(9278644)
    draws = rng.integers(REPEATS, size=(4000, REPEATS))

    # Aggregate the same case mix for all repetitions before resampling.
    def values(df):
        g = df.groupby("rep").mean(numeric_only=True)
        if len(g) != REPEATS or len(df) % REPEATS:
            raise ValueError("missing repetitions")
        levels = [
            g.dmse,
            g.dave,
            (g.cmse + g.tmse) * 0.5,
            (g.ccalsq + g.tcalsq) * 0.5,
            g.dcmse,
            g.dvar,
        ]
        return np.column_stack(levels)

    left, right = values(base), values(other)
    unit = 1.0 if base.ot.iloc[0] == "continuous" else 100.0

    def metrics(x):
        return np.column_stack([unit * np.sqrt(x[:, :4]), 100.0 * (1.0 - x[:, 4] / x[:, 5])])

    obs = (metrics(right.mean(0, keepdims=True)) - metrics(left.mean(0, keepdims=True)))[0]
    boot = metrics(right[draws].mean(1)) - metrics(left[draws].mean(1))
    each = metrics(right) - metrics(left)
    for j, name in enumerate(("cate", "avg", "arm", "cal", "gain")):
        low, high = np.quantile(boot[:, j], [0.025, 0.975])
        wins = int((each[:, j] * (1 if j == 4 else -1) > 0).sum())
        yield {"metric": name, "change": obs[j], "lo": low, "hi": high, "improved": wins}


def analyze(a, identity):
    results = []
    for k in range(REPEATS):
        for i in range(37):
            v = json.loads((a.out / f"{k}_{i}.json").read_text())
            if v["version"] != identity or tuple(d["method"] for d in v["results"]) != NAMES:
                raise ValueError("wrong version or missing methods")
            if any(row["rep"] != k or row["index"] != i for row in v["results"]):
                raise ValueError("case mismatch")
            results.extend(v["results"])
    frame = pd.DataFrame(results)
    if frame.duplicated(["rep", "index", "method"]).any():
        raise ValueError("duplicate study")
    count = frame.groupby(["index", "method"]).source.nunique()
    if not (count == REPEATS).all():
        raise ValueError("reused observations")
    original = pd.read_csv(a.scores / "moments.csv")
    if len(original[original.method == "all"]) != 37:
        raise ValueError("incomplete reference")
    frame.to_csv(a.out / "cases.csv", index=False)
    for name, g in [
        ("overall", []),
        ("by_history", ["history"]),
        ("by_study", ["study"]),
        ("by_rep", ["rep"]),
    ]:
        keys = ["ot", "method", *g]
        scores = summary(frame, keys)
        scores.merge(
            frame.groupby(keys, as_index=False)[["original", "challenger"]].mean(), on=keys
        ).to_csv(a.out / (name + ".csv"), index=False)
    delta = []
    for ot, data in frame.groupby("ot"):
        for part, sub in (
            ("all", data),
            ("histories", data[data.history]),
            ("table", data[~data.history]),
        ):
            for row in estimate(sub):
                delta.append({"ot": ot, "panel": part, **row})
    pd.DataFrame(delta).to_csv(a.out / "paired.csv", index=False)
    print(pd.DataFrame(delta).round(4).to_string(index=False))


def run(a):
    if open_studies.digest(a.bundle / "model.json") != a.frozen:
        raise ValueError("unexpected bundle")
    identity = version(a)
    if a.part is None:
        return analyze(a, identity)
    if not 0 <= a.part < a.parts:
        raise ValueError("invalid partition")
    suite = open_studies.source(a.source)
    specs = suite.get_tier1_specs("full_dev")
    if len(specs) != 37:
        raise ValueError("wrong development release")
    a.out.mkdir(parents=True, exist_ok=True)
    reader = Estimator.load(a.bundle)
    start = time.monotonic()
    for k in range(a.part, REPEATS, a.parts):
        for i in list(range(29, 35)) + list(range(29)) + [35, 36]:
            dest = a.out / f"{k}_{i}.json"
            if dest.exists():
                if json.loads(dest.read_text())["version"] != identity:
                    raise ValueError("changed protocol")
                continue
            spec = renew(specs[i], k)
            result = evaluate(reader, suite, spec, k, i)
            tmp = dest.with_suffix(f".{os.getpid()}.partial")
            tmp.write_text(
                json.dumps(
                    {"version": identity, "results": result},
                    allow_nan=False,
                    default=lambda v: v.item(),
                )
            )
            tmp.replace(dest)
            # No incremental treatment performance summaries.
            print(k, i, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", type=int, nargs="?")
    p.add_argument("--parts", type=int, default=2)
    p.add_argument("--bundle", type=Path, default=Path("lab/release"))
    p.add_argument("--scores", type=Path, default=Path("lab/other/results"))
    p.add_argument("--source", type=Path, default=Path("lab/other/benchmarks"))
    p.add_argument("--out", type=Path, default=Path("lab/renewed"))
    p.add_argument("--frozen", required=True)
    run(p.parse_args())
