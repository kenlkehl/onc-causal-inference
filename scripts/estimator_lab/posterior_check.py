"""How should a recording error affect adjustment? Paired sensitivity experiments.

Treatment may be chosen using latent information or reports. All mixtures
have the same assignment probability given the reports. No knowledge of
this mixture is supplied to the estimator.
"""

import argparse
import json
import time
import warnings
from itertools import product
from pathlib import Path

import numpy as np

from oci.estimator_lab.posterior import GRID, Observations, predict
from oci.estimator_lab.study import ENDPOINTS, Study

from .development import Example
from .hints import diagnostic, features, histories
from .hints_panel import COUNT, LAWS, observation, profiles
from .metrics import fingerprint, score

SCENARIOS = (
    ("random", False, 1.0),
    ("record", True, 0.0),
    ("mixed", True, 0.5),
    ("hidden", True, 1.0),
)


def studies(i):
    config = profiles(i)
    n = config["n"]
    records = histories(**config)
    _, x = next(features(records.notes, n, ["categorical"], cutoff=1.2))
    check = diagnostic(records, n, x)
    if not x.shape[1]:
        x = np.zeros((len(x), 1))
    basis = Observations.from_means(x[:n])
    for ot, law in product(ENDPOINTS, LAWS):
        for scenario, obs, share in SCENARIOS:
            a, y, e, h, target, hidden, unit = observation(
                config, records, ot, law, obs, share=share
            )
            study = Study(x[:n], a, y, x[n:], ot, e, h)
            outputs, weights = predict(study, prepared=basis)
            labels = dict(**config, **check, ot=ot, law=law, scenario=scenario, population=i)
            ex = Example(study, target, unit, labels)
            oracle = Example(study, hidden, unit, labels)
            yield {
                "labels": labels,
                "sha": fingerprint(ex),
                "mass": weights.tolist(),
                "assumed": float(weights @ GRID),
                "scores": {name: score(v, ex) for name, v in outputs.items()},
                "given_state": {name: score(v, oracle) for name, v in outputs.items()},
            }


def run(a):
    if not 0 <= a.part < a.parts or a.count < 1:
        raise ValueError("invalid partition")
    start = time.monotonic()
    a.out.mkdir(exist_ok=True, parents=True)
    for k in range(a.part, a.count, a.parts):
        i = -1 - k if a.smoke else k
        file = a.out / f"block_{i}.jsonl"
        if file.exists():
            raise FileExistsError(file)
        tmp = file.with_suffix(".tmp")
        with warnings.catch_warnings(), tmp.open("x") as f:
            warnings.simplefilter("error", RuntimeWarning)
            for j, item in enumerate(studies(i), 1):
                f.write(json.dumps(item, allow_nan=False, default=lambda y: y.item()) + "\n")
                if j == 1 or not j % 20:
                    print(
                        i,
                        j,
                        item["labels"]["width"],
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
        tmp.replace(file)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", type=int)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--count", type=int, default=COUNT)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", type=Path, default=Path("lab/posterior"))
    run(p.parse_args())
