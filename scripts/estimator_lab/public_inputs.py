"""Extract strictly factual copies of the 37 public development tasks.

Use the unchanged all-input encoder. The simulator is called separately
by the evaluator only after the fixed predictions for a study are available.
Keep matrices local and separate from score reports.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from oci.estimator_lab.api import Estimator
from oci.estimator_lab.study import Study

from .open_studies import digest, inputs, options, source


def observed(study, model):
    base, data = inputs(study)
    name, kw = next(options(base, data))
    if name != "all":
        raise ValueError("all available inputs required")
    obs, info = model.study(**kw)
    table = data["x"][0].shape[1] if "x" in data else 0
    widths = [table] + [
        info.get(k, 0)
        for k in ("neural_columns", "local_columns", "timing_columns", "series_columns")
    ]
    if sum(widths) != obs.x.shape[1] or obs.outcome not in ("binary", "continuous"):
        raise ValueError((widths, obs.x.shape))
    groups = np.repeat(np.arange(len(widths)), widths)
    return obs, groups


def identifier(obs):
    h = hashlib.sha256(obs.outcome.encode())
    for values in (obs.x, obs.query, obs.a, obs.y):
        h.update(str(values.shape).encode())
        h.update(np.asarray(values, dtype="<f8").tobytes())
    return h.hexdigest()


def load(file, frozen):
    with np.load(file, allow_pickle=False) as z:
        model = Study(z["x"], z["a"], z["y"], z["query"], str(z["ot"]))
        if frozen != str(z["bundle"]) or str(z["fingerprint"]) != identifier(model):
            raise ValueError("changed features")
        return model, z["group"], str(z["observation"])


def prepare(a):
    suite = source(a.source)
    if digest(a.bundle / "model.json") != a.frozen:
        raise ValueError("different model")
    fitted = Estimator.load(a.bundle)
    specs = suite.get_tier1_specs("full_dev")
    a.out.mkdir(parents=True, exist_ok=True)
    for i in list(range(29, 35)) + [j for j in range(len(specs)) if j < 29 or j >= 35]:
        if i % a.parts != a.part:
            continue
        path = a.out / f"public_{i}.npz"
        original = json.loads((a.original / f"case_{i}.json").read_text())
        if original["bundle"] != a.frozen:
            raise ValueError("unexpected primary")
        if path.exists():
            load(path, a.frozen)
            continue
        study = suite.build_tier1_study(specs[i])[0]
        study.validate()
        obs, groups = observed(study, fitted)
        if obs.n != original["results"][0]["n"]:
            raise ValueError("incorrect context")
        tmp = path.with_suffix(".tmp")
        with tmp.open("xb") as f:
            np.savez(
                f,
                x=obs.x,
                a=obs.a,
                y=obs.y,
                query=obs.query,
                ot=obs.outcome,
                group=groups,
                observation=study.input_digest(),
                fingerprint=identifier(obs),
                bundle=a.frozen,
            )
        tmp.replace(path)
        print(i, obs.n, obs.x.shape[1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", type=int)
    p.add_argument("--parts", type=int, default=2)
    p.add_argument("--frozen", required=True)
    p.add_argument("--bundle", type=Path, default=Path("lab/release"))
    p.add_argument("--source", type=Path, default=Path("lab/other/benchmarks"))
    p.add_argument("--out", type=Path, default=Path("lab/factual_public"))
    p.add_argument("--original", type=Path, default=Path("lab/other/results"))
    prepare(p.parse_args())
