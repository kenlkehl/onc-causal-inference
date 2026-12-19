"""Audit validation stopping in the symmetric known-nuisance case.

Replay the existing effect learner and record diagnostics in evaluation mode.
The oracle is used only after all predictions have been committed in memory.
"""

import argparse
import csv
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import mlp
from .analyze import write
from .oracle_mlp import BLOCKS, block_data


def replay(x, z, future, seed, epochs=mlp.EPOCHS):
    paths = []
    original = mlp.fit_effect_fold
    fit = mlp.tune

    def trace(r, s, train, valid, known, xval, x, apply, checks, fold_seed):
        preds = []

        def tune(net, inputs, labels, objective, evaluate, steps):
            def record(model):
                val = evaluate(model)
                if model.training or torch.is_grad_enabled():
                    raise ValueError("expected evaluation mode")
                # With r=1, |s|=1 and a known zero intercept, scale is one.
                y = model(inputs)[:, 0]
                loss = (labels[:, 1] - y + y.mean()).square().mean()
                preds.append(
                    (model(apply)[:, 0].double().numpy(), float(loss), float(val))
                )
                return val

            return fit(net, inputs, labels, objective, record, steps)

        with patch.object(mlp, "tune", tune):
            pred, best = original(
                r, s, train, valid, known, xval, x, apply, checks, fold_seed
            )
        if len(preds) != len(checks):
            raise ValueError("unexpected checkpoint schedule")
        np.testing.assert_allclose(
            pred, preds[checks.index(best[0])][0], rtol=1e-6, atol=1e-7
        )
        paths.append(preds)
        return pred, best

    with patch.object(mlp, "fit_effect_fold", trace):
        final, early = mlp.effect(
            x,
            np.ones(len(z)),
            z.astype(float),
            future,
            known_zero=True,
            seed=seed,
            checkpoints=epochs,
        )
    rows = []
    for step, folds in zip(epochs, zip(*paths, strict=True), strict=True):
        full, train, valid = zip(*folds, strict=True)
        fitted = np.mean(full, axis=0)
        prediction = fitted[len(z) :] - fitted[: len(z)].mean()
        rows.append((step, float(np.mean(train)), float(np.mean(valid)), prediction))
    return final, early, rows


def run(root, part, parts):
    target = root / "oracle_mlp" / "trajectories"
    target.mkdir(exist_ok=True, parents=True)
    n, p = 20000, 500
    for block in range(part, BLOCKS, parts):
        file = target / f"path_{block}.csv"
        if file.exists():
            continue
        with (root / "oracle_mlp" / f"block_{block}.csv").open() as src:
            [ref] = [
                v
                for v in csv.DictReader(src)
                if int(v["n"]) == n and int(v["p"]) == p and float(v["d"]) == 0.12
            ]
        sign, u, raw, q = block_data(block)
        prod = raw[:, 0] * raw[:, 1]
        qq = q[:, 0] * q[:, 1]
        d = 0.12 * sign
        z = 2 * (u < 0.5 + 0.5 * d * prod.astype(float)).astype(np.float32) - 1
        truth = qq.astype(float) * d
        order = np.random.default_rng([88661139, block, p]).permutation(p)
        x = np.ascontiguousarray(raw[:, order])
        query = np.ascontiguousarray(q[:, order])
        rows = []
        for method, inp, future in (
            ("raw", x, query),
            ("append", np.column_stack([x, prod]), np.column_stack([query, qq])),
            ("compact", raw[:, :2], q[:, :2]),
        ):
            final, early, path = replay(inp, z, future, 13431920 + 3 * block)
            np.testing.assert_allclose(
                np.mean((final - truth) ** 2),
                float(ref[method]),
                rtol=1.0e-6,
                atol=1.0e-9,
            )
            np.testing.assert_allclose(np.mean(early), float(ref[method + "_epochs"]))
            np.testing.assert_allclose(
                np.mean(np.array(early) == 0), float(ref[method + "_zero"])
            )
            for step, train, valid, y in path:
                rows.append(
                    {
                        "block": block,
                        "method": method,
                        "epoch": step,
                        "train": train,
                        "validation": valid,
                        "mse": np.mean((y - truth) ** 2),
                        "power": np.mean(y**2),
                        "projection": np.mean(y * truth) / d**2,
                    }
                )
        tmp = file.with_suffix(".tmp")
        write(tmp, rows)
        tmp.replace(file)
        print(block, flush=True)


def summary(root):
    import pandas as pd

    folder = root / "oracle_mlp"
    data = pd.concat(
        [pd.read_csv(folder / "trajectories" / f"path_{i}.csv") for i in range(BLOCKS)]
    )
    keys = ["method", "epoch", "block"]
    idx = pd.MultiIndex.from_product(
        [["append", "compact", "raw"], mlp.EPOCHS, range(BLOCKS)], names=keys
    )
    if not data.set_index(keys).sort_index().index.equals(idx):
        raise ValueError("incomplete replay")
    np.testing.assert_allclose(
        data.mse, 0.12**2 * (1 - 2 * data.projection) + data.power, atol=1e-10
    )
    rows = []
    for (method, epoch), r in data.groupby(["method", "epoch"]):
        rows.append(
            {
                "method": method,
                "epoch": epoch,
                "blocks": len(r),
                "train": r.train.mean(),
                "validation": r.validation.mean(),
                "rmse": 100 * np.sqrt(r.mse.mean()),
                "rms_prediction": 100 * np.sqrt(r.power.mean()),
                "slope": r.projection.mean(),
            }
        )
    write(folder / "trajectory.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("part", type=int, nargs="?", default=0)
    p.add_argument("--parts", type=int, default=4)
    p.add_argument("--summary", action="store_true")
    args = p.parse_args()
    if not 0 <= args.part < args.parts:
        p.error("part out of range")
    torch.set_num_threads(1)
    if args.summary:
        summary(args.root)
    else:
        run(args.root, args.part, args.parts)
