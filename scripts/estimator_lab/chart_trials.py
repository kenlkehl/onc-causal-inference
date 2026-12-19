"""Generate randomized factorial tasks for learning from pretreatment text.

The simulator is deliberately separate from the fit. It consumes a private
table internally. It emits a binary randomized treatment and one observed
response per patient per distinct study, never both potential endpoints,
an individual effect, an assignment law, feature roles, or simulator fields.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.special import expit

from .history import cohorts


def standardize(x):
    x = x - x.mean()
    return np.clip(x / max(1.0e-10, x.std()), -4.0, 4.0)


def measures(x):
    if x.ndim != 2 or np.isinf(x).any() or len(x) < 16:
        raise ValueError("invalid simulator records")
    mask = np.isnan(x)
    avg = np.nansum(x, axis=0) / np.maximum(1, (~mask).sum(0))
    z = np.column_stack([np.nan_to_num(x - avg), mask])
    sd = z.std(0)
    ok = sd > 1.0e-8
    if ok.sum() < 3:
        raise ValueError("insufficient variation")
    return np.ascontiguousarray(np.clip((z[:, ok] - z[:, ok].mean(0)) / sd[ok], -3.5, 3.5).T)


def function(z, rng):
    """One independently drawn sum of terms, with up to three arguments per term."""
    p, n = z.shape
    for _ in range(30):
        value = np.zeros(n)
        for _ in range(rng.choice([1, 1, 2, 3, 6])):
            k = int(rng.choice([1, 2, 3], p=[0.59, 0.26, 0.15]))
            ix = rng.choice(p, k, replace=False)
            mode = rng.integers(5)
            x = z[ix]
            if mode == 0:
                x = np.tanh(rng.uniform(0.6, 2.2) * x)
            if mode == 1:
                x = np.sign(x - rng.normal(0, 0.6, size=(k, 1)))
            if mode == 2:
                x = np.maximum(x + rng.normal(0, 0.5, size=(k, 1)), 0.0)
            if mode == 3:
                term = np.sin(rng.uniform(0.3, 1.8) * x.sum(0))
            else:
                term = x.prod(0)
            value += rng.normal() * standardize(term)
        if value.std() > 1.0e-5:
            return standardize(value)
    raise ValueError("no simulated variation")


def simulate(z, index, seed):
    rng = np.random.default_rng([seed, index])
    n = z.shape[1]
    a = rng.integers(2, size=n, dtype=np.uint8)
    baseline = function(z, rng) * np.exp(rng.uniform(np.log(0.45), np.log(1.9)))
    constant = rng.uniform(-0.8, 0.8)
    mode = rng.random()
    if mode < 0.10:
        effect = 0.0
    elif mode < 0.20:
        effect = constant
    else:
        magnitude = np.exp(rng.uniform(np.log(0.12), np.log(1.6)))
        effect = constant + function(z, rng) * magnitude
    signal = baseline + (a.astype(float) - rng.uniform()) * effect
    endpoint = int(rng.integers(3))
    if endpoint == 0:
        y = rng.random(n) < expit(rng.uniform(-2.6, 2.6) + signal)
    elif endpoint == 1:
        noise = rng.normal(size=n) if rng.random() < 0.5 else rng.standard_t(6, size=n) * 0.82
        y = rng.normal() * 4 + np.exp(rng.uniform(-1.0, 1.0)) * (
            signal + noise * rng.uniform(0.5, 1.7)
        )
    else:
        shape = rng.uniform(0.6, 2.2)
        if mode > 0.2 and rng.random() < 0.5:
            shape = shape * np.exp(a * rng.uniform(-0.65, 0.65))
        scale = np.exp(np.clip(rng.uniform(-1.0, 1.0) + 0.7 * signal, -6.0, 6.0))
        time = scale * rng.exponential(size=n) ** (1.0 / shape)
        y = rng.uniform(180.0, 2200.0) * np.minimum(time, 1.0)
    return a, np.asarray(y, np.float32)


def design(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def create(data, *, tasks=384, seed=528743):
    if tasks < 2:
        raise ValueError("multiple trials required")
    z = measures(data)
    a = np.empty((len(data), tasks), np.uint8)
    y = np.empty((len(data), tasks), np.float32)
    for k in range(tasks):
        a[:, k], y[:, k] = simulate(z, k, seed)
    if not np.isfinite(y).all() or (y.std(0) <= 1.0e-7).any():
        raise ValueError("invalid factual responses")
    return a, y


def run(a):
    _, ix, allowed, _ = cohorts(a.root)
    ids = np.flatnonzero(allowed)
    table = np.load(a.root / "train" / "documented.fp64.npy", mmap_mode="r", allow_pickle=False)
    if len(table) != len(ix):
        raise ValueError("training table is out of alignment")
    treatment, y = create(table[ids], tasks=a.tasks, seed=a.seed)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    with a.out.open("xb") as f:
        np.savez(f, treatment=treatment, response=y, identity=design(ids))
    print(
        "factual",
        y.shape,
        "treated",
        np.round(treatment.mean(0).min(), 4),
        np.round(treatment.mean(0).max(), 4),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--tasks", type=int, default=384)
    p.add_argument("--seed", type=int, default=528743)
    run(p.parse_args())
