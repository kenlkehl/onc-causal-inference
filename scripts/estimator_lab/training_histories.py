"""Simulate *factual* endpoints for learning representations across studies.

The output has the patient row, assigned arm and one response per task.
The generator and its coefficients are never imported by a model. Several
distinct studies reuse the same auxiliary patients. Their diseases are
excluded from the new text evaluation.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import expit

from .history import cohorts


def normalize(x):
    z = x - x.mean(0)
    return np.clip(z / np.maximum(z.std(0), 1e-6), -3.5, 3.5)


def task(x, rng):
    def term(order=None):
        if order is None:
            order = rng.choice([1, 2, 3], p=[0.68, 0.22, 0.10])
        cols = rng.choice(x.shape[1], order, replace=False)
        u = x[:, cols]
        style = rng.integers(5)
        if style == 0:
            u = np.tanh(1.5 * u)
        if style == 1:
            u = np.sign(u - rng.uniform(-0.8, 0.8, size=order))
        out = np.prod(u, axis=1)
        return rng.choice([-1.0, 1.0]) * normalize(out)

    def law():
        return normalize(sum(term() for _ in range(rng.integers(2, 9))))

    baseline = law()
    if rng.random() < 0.2:
        conf = 0.0
    else:
        conf = normalize(law() + rng.uniform(-1.0, 1.0) * baseline) * rng.uniform(0.6, 1.8)
    a = rng.random(len(x)) < expit(conf + rng.uniform(-1.5, 1.5))
    delta = rng.uniform(-1.3, 1.3) if rng.random() < 0.8 else 0.0
    if rng.random() < 0.65:
        delta += rng.uniform(0.3, 1.6) * law()
    logit = rng.uniform(-1.5, 1.5) + rng.uniform(0.6, 2.2) * baseline + (a - rng.random()) * delta
    y = rng.random(len(x)) < expit(logit)
    return a, y


def simulate(root, output, count=256, seed=49788, single=False):
    _, _, keep, _ = cohorts(root)
    rows = np.flatnonzero(keep)
    recorded = np.load(root / "train" / "documented.fp64.npy", mmap_mode="r")[rows, :70]
    x = normalize(np.where(np.isfinite(recorded), recorded, np.nanmedian(recorded, axis=0)))
    if not np.isfinite(x).all():
        raise ValueError("invalid source")
    if single:
        if not 1 <= count <= len(rows) // 100:
            raise ValueError("at least 100 patients per auxiliary study")
        index = np.random.default_rng([92872, seed]).permutation(len(rows)) % count
        a = np.empty(len(rows), bool)
        y = np.empty_like(a)
        for i in range(count):
            ix = np.flatnonzero(index == i)
            a[ix], y[ix] = task(x[ix], np.random.default_rng([779128, seed, i]))
        np.savez(output, rows=rows, a=a, y=y, study=index)
        return
    a = np.empty((len(rows), count), bool)
    y = np.empty_like(a)
    for i in range(count):
        rng = np.random.default_rng([seed, i])
        a[:, i], y[:, i] = task(x, rng)
        if i % 32 == 31:
            print(i + 1, flush=True)
    np.savez(output, rows=rows, a=a, y=y)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, default=256)
    p.add_argument("--single", action="store_true")
    opts = p.parse_args()
    simulate(opts.root, opts.output, opts.count, single=opts.single)
