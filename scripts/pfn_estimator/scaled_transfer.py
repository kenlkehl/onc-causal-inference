"""Transfer the rate chosen for the input-scaled MLP to the unchanged panels."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import mlp_optimization
from .classical import measures, study_inputs
from .mlp_optimization import estimate, fit_effect
from .oracle_pfn import BLOCKS, paired_cases
from .run import digest_file

METHODS = ("scaled_constant", "scaled_r")


def standard(root, part, parts, lr):
    for i, (meta, data) in enumerate(study_inputs(root)):
        if i % parts != part:
            continue

        def job(meta=meta, data=data):
            x, t, y, event, control, truth, unit = data
            arms, flat, tau = estimate(
                x[: len(t)],
                t,
                y,
                x[len(t) :],
                "scaled",
                lr,
                endpoint=meta["ot"],
                event=event,
                constant=True,
            )
            results = {
                "scaled_constant": measures(flat, control, truth, unit),
                "scaled_r": measures(arms, control, truth, unit),
            }
            return {"results": results, "raw_mse": np.mean(((tau - truth) / unit) ** 2)}

        yield i, meta, job


def symmetric(root, part, parts, lr):
    for b in range(part, BLOCKS, parts):
        for offset, (meta, data, _) in enumerate(paired_cases(root, b)):

            def job(data=data, b=b):
                x, t, y, _, _, target, _ = data
                z = (2 * t - 1) * (2 * y - 1)
                resid = np.column_stack([np.ones(len(t)), z])
                tau, epochs = fit_effect(
                    x[: len(t)],
                    resid,
                    x[len(t) :],
                    "scaled",
                    lr,
                    known_zero=True,
                    seed=13431920 + 3 * b,
                )
                return {"mse": np.mean((tau - target) ** 2), "epochs": epochs}

            yield 16 * b + offset, meta, job


def run(root, part, parts, oracle):
    folder = root / "scaled_transfer"
    folder.mkdir(exist_ok=True)
    target = "oracle" if oracle else "scores"
    path = folder / f"{target}_{part}_{parts}.jsonl"
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".tmp")
    rows = []
    if tmp.exists():
        rows = [json.loads(v) for v in tmp.read_text().split("\n")[:-1]]
        tmp.write_text("".join(json.dumps(v) + "\n" for v in rows))
    script = digest_file(__file__)
    estimator = digest_file(mlp_optimization.__file__)
    lr = json.loads((root / "optimization" / "chosen.json").read_text())["scaled"]
    if lr != 0.03:
        raise ValueError("changed selection")
    stream = symmetric if oracle else standard
    start = time.monotonic()
    count = 0
    with tmp.open("a") as f:
        for i, meta, job in stream(root, part, parts, lr):
            count += 1
            expected = dict(
                meta, script=script, estimator=estimator, case_id=i, rate=lr
            )
            if count <= len(rows):
                if any(rows[count - 1][k] != v for k, v in expected.items()):
                    raise ValueError("mismatched inputs")
                continue
            row = dict(**expected, **job())
            f.write(json.dumps(row, allow_nan=False, default=lambda z: z.item()) + "\n")
            f.flush()
            if count % 5 == 0 or count == 1:
                print(
                    target,
                    part,
                    count,
                    i,
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    required = (
        len(range(part, BLOCKS, parts)) * 16
        if oracle
        else len(range(part, 1452, parts))
    )
    if count != required or len(rows) > count:
        raise ValueError("wrong case count")
    tmp.replace(path)
    print(target, part, "done", count, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("part", type=int)
    parser.add_argument("--parts", type=int, default=3)
    parser.add_argument("--oracle", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("part out of range")
    torch.set_num_threads(1)
    run(args.root, args.part, args.parts, args.oracle)
