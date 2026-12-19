"""Paired randomized task experiment using the same anonymous time directions."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.signs import estimate

from .soft_search import fit
from .trajectory_panel import learn, simulate
from .trajectory_search import observed


def one(seed, setting, t, deltas, n=20000, d=32, q=2048, reps=8):
    truth, obs, query, _ = simulate(seed, n, d, t, setting, q=q)
    base = seed + 100000 * t
    signs = np.random.default_rng([41031, base]).choice([-1.0, 1.0], size=d)
    obs *= signs
    query *= signs
    center, w, _ = learn(obs)
    x = (obs[-1] - center) @ w
    z = (query - center) @ w
    # Each column of h receives an independent fit. No information is
    # shared between effect sizes or tasks even though fitting is batched.
    h, target = map(
        np.hstack, zip(*(observed(truth, base, n, reps, b) for b in deltas), strict=True)
    )
    model, e = fit(x, h, z, intercept=False)
    hard = estimate(x, h, z)
    for name, value in (
        ("hard", hard),
        ("soft", model),
        ("average", np.broadcast_to(h.mean(0), target.shape)),
        ("soft_mean", model + h.mean(0)),
    ):
        for j, b in enumerate(deltas):
            sl = slice(j * reps, (j + 1) * reps)
            v = value[:, sl]
            y = target[:, sl]
            row = {
                "seed": seed,
                "setting": setting,
                "t": t,
                "method": name,
                "amplitude": b,
                "n": n,
                "reps": reps,
                "mse": np.mean((v - y) ** 2),
                "between": np.mean(np.var(v, axis=0)),
                "bias": np.mean(v - y),
                "ave": np.mean((v - y).mean(0) ** 2),
            }
            if name == "soft":
                row["e_reject"] = np.mean(e[sl] >= np.log(100.0))
            yield row


def run(a):
    start = time.monotonic()
    a.out.mkdir(exist_ok=True, parents=True)
    for seed in range(a.part, a.seeds, a.parts):
        out = a.out / f"trial_{seed}.csv"
        if out.exists():
            raise FileExistsError(out)
        data = []
        for case in a.cases:
            for t in a.visits:
                data.extend(one(seed, case, t, a.sizes))
                print(seed, case, t, round(time.monotonic() - start, 2), flush=True)
        pd.DataFrame(data).to_csv(out, index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", type=int)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("lab/soft_temporal"))
    p.add_argument("--cases", nargs="+", default=["noisy", "spread", "irregular", "tied", "short"])
    p.add_argument("--sizes", nargs="+", type=float, default=[0.0, 0.025, 0.05, 0.10])
    p.add_argument("--visits", nargs="+", type=int, default=[8])
    p.add_argument("--seeds", type=int, default=64)
    a = p.parse_args()
    if not 0 <= a.part < a.parts:
        p.error("invalid partition")
    run(a)
