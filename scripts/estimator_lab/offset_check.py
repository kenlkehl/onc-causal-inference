"""Reassess the public development suite after fitting two arm intercepts.

The default new condition moves halfway toward cross-fitted context
estimates. The original and full versions are both retained for comparison.
"""

import argparse
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.api import Estimator

from . import align_means, open_studies, public_inputs, renew_studies
from .development import Example
from .metrics import score, summary

REPEATS = renew_studies.REPEATS
METHODS = ("locked", "aligned", "half")


def trial(base, k):
    if k not in range(REPEATS) or not 0 <= base.seed < 1000000:
        raise ValueError("unexpected draw")
    return replace(base, seed=683000000 + 1000000 * k + base.seed)


def evaluate(model, suite, spec, rep, i):
    # Do not pass the generator or scoring data into the two-arm estimator.
    observed = suite.build_tier1_study(spec)[0]
    observed.validate()
    key = observed.input_digest()
    study, group = public_inputs.observed(observed, model)
    predictions, info = align_means.estimates(study, model.model)
    if tuple(predictions) != METHODS:
        raise ValueError("unexpected conditions")
    hashes = {
        k: hashlib.sha256(np.asarray(p, dtype="<f8").tobytes()).hexdigest()
        for k, p in predictions.items()
    }
    other, truth = suite.build_tier1_study(spec)
    if key != observed.input_digest() or key != other.input_digest():
        raise ValueError("observations changed")
    expected = np.column_stack([truth.mu0_q, truth.mu1_q])
    np.testing.assert_allclose(expected[:, 1] - expected[:, 0], truth.cate_q, atol=1.0e-6)
    unit = 1.0 if study.outcome == "binary" else float(study.y.std())
    example = Example(study, expected, unit, {})
    return [
        dict(
            rep=rep,
            index=i,
            study=truth.study_id,
            ot=study.outcome,
            method=k,
            history=bool((group > 0).any()),
            source=key,
            prediction=hashes[k],
            **info,
            **score(v, example),
        )
        for k, v in predictions.items()
    ]


def analyze(directory, lock):
    rows = []
    for k in range(REPEATS):
        for i in range(37):
            data = json.loads((directory / f"{k}_{i}.json").read_text())
            if data["version"] != lock or tuple(r["method"] for r in data["results"]) != METHODS:
                raise ValueError("unpaired methods")
            for row in data["results"]:
                if (row["rep"], row["index"]) != (k, i):
                    raise ValueError("unpaired studies")
                rows.append(row)
    frame = pd.DataFrame(rows)
    if not frame.groupby(["index", "method"]).source.nunique().eq(REPEATS).all():
        raise ValueError("duplicate observations")
    for key, fields in [
        ("overall", []),
        ("by_history", ["history"]),
        ("by_study", ["study"]),
        ("by_rep", ["rep"]),
    ]:
        summary(frame, ["ot", "method", *fields]).to_csv(directory / (key + ".csv"), index=False)
    frame.to_csv(directory / "cases.csv", index=False)
    delta = []
    for ot, d in frame.groupby("ot"):
        for condition, q in [("all", d), ("histories", d[d.history]), ("table", d[~d.history])]:
            for method in ("half", "aligned"):
                # Reuse exactly the paired resampling and unit conventions.
                pair = q[q.method.isin(["locked", method])].copy()
                pair["method"] = pair.method.replace({method: renew_studies.PRIMARY})
                delta.extend(
                    {"ot": ot, "panel": condition, "method": method, **r}
                    for r in renew_studies.estimate(pair)
                )
    pd.DataFrame(delta).to_csv(directory / "paired.csv", index=False)
    print(lock, len(frame), flush=True)


def run(a):
    if open_studies.digest(a.bundle / "model.json") != a.frozen:
        raise ValueError("unexpected model")
    code = [
        Path(__file__),
        *(Path(m.__file__) for m in (align_means, open_studies, public_inputs, renew_studies)),
    ]
    lock = hashlib.sha256(b"".join(p.read_bytes() for p in code) + a.frozen.encode()).hexdigest()
    if a.part is None:
        return analyze(a.out, lock)
    if not 0 <= a.part < a.parts:
        raise ValueError("invalid part")
    suite = open_studies.source(a.source)
    specs = suite.get_tier1_specs("full_dev")
    if len(specs) != 37:
        raise ValueError("different development suite")
    model = Estimator.load(a.bundle)
    a.out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    for k in range(a.part, REPEATS, a.parts):
        for i in list(range(29, 35)) + list(range(29)) + [35, 36]:
            dest = a.out / f"{k}_{i}.json"
            if dest.exists():
                if json.loads(dest.read_text())["version"] != lock:
                    raise ValueError("cached analysis changed")
                continue
            rows = evaluate(model, suite, trial(specs[i], k), k, i)
            tmp = dest.with_suffix(".partial")
            tmp.write_text(
                json.dumps(
                    {"version": lock, "results": rows}, allow_nan=False, default=lambda v: v.item()
                )
            )
            tmp.replace(dest)
            print(k, i, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", nargs="?", type=int)
    p.add_argument("--parts", type=int, default=2)
    p.add_argument("--out", type=Path, default=Path("lab/mean_checks"))
    p.add_argument("--source", type=Path, default=Path("lab/other/benchmarks"))
    p.add_argument("--bundle", type=Path, default=Path("research_models/study_effects"))
    p.add_argument("--frozen", required=True)
    run(p.parse_args())
