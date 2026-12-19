"""Can a sequence of unlabeled measurements move the one-snapshot bound?

This is a randomized, centered binary experiment for studying representation
learning. It is separate from the observational model comparison.
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from oci.estimator_lab.signs import estimate

from .trajectory_panel import learn, simulate


def observed(patient, seed, n, reps, delta):
    """Each response is a different trial. No sharing of outcome data."""
    rng = np.random.default_rng([997534, seed])
    d = patient.shape[1]
    indices = np.asarray([rng.choice(d, 3, replace=False) for _ in range(reps)])
    tau = delta * np.sign(np.prod(patient[:, indices], 2)) * rng.choice([-1, 1], size=reps)
    a = rng.integers(2, size=(n, reps))
    y = rng.random(size=(n, reps)) < (0.5 + (a - 0.5) * tau[:n])
    h = (2 * a - 1) * (2 * y - 1)
    return h, tau[n:]


def run_one(seed, setting, visits, n=20000, d=32, q=2048, reps=8, delta=0.05):
    # Use fresh trajectories for each visit count and trial block.
    # Paired estimators use identical patients, assignments and responses.
    z, obs, x, _ = simulate(seed, n, d, visits, setting, q=q)
    base = seed + 100000 * visits
    # Independent column flips remove the QR convention on diagonal
    # signs. With a Gaussian input matrix the resulting rotation is Haar.
    signs = np.random.default_rng([41031, base]).choice([-1.0, 1.0], size=d)
    obs *= signs
    x *= signs
    center, w, _ = learn(obs)
    matrices = {
        "snapshot": (obs[-1], x),
        "temporal": ((obs[-1] - center) @ w, (x - center) @ w),
        "individual": (z[:n], z[n:]),
    }
    for amplitude in (delta, 0.0):
        h, target = observed(z, base, n, reps, amplitude)
        for name, (ctx, new) in matrices.items():
            # No treatment labels, query truths, or alignment are supplied
            # when fitting the representation. One noisy response per patient
            # suffices for each separate interaction search.
            prediction = estimate(ctx, h, new)
            yield {
                "setting": setting,
                "seed": seed,
                "n": n,
                "d": d,
                "reps": reps,
                "T": visits,
                "view": name,
                "amplitude": amplitude,
                "mse": np.mean((prediction - target) ** 2),
                "found": float(np.mean(np.any(prediction != 0, axis=0))),
                "false_sd": np.mean(prediction**2) ** 0.5 if not amplitude else 0.0,
            }


def run(a):
    if not 0 <= a.part < a.parts:
        raise ValueError("invalid partition")
    a.out.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    for setting in a.case:
        for t in a.visits:
            for j in range(a.part, a.seeds, a.parts):
                out = a.out / f"{setting}_{t}_{j}.csv"
                if out.exists():
                    continue
                row = list(run_one(j, setting, t, reps=a.reps))
                partial = out.with_suffix(".part")
                with partial.open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(row[0]))
                    w.writeheader()
                    w.writerows(row)
                partial.replace(out)
                if (j // a.parts + 1) % 8 == 0:
                    print(setting, t, j, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", type=int)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("lab/temporal_search"))
    p.add_argument("--seeds", type=int, default=64)
    p.add_argument("--visits", type=int, nargs="+", default=[2, 8, 20])
    p.add_argument("--case", nargs="+", default=["spread", "short", "tied"])
    p.add_argument("--reps", type=int, default=8)
    run(p.parse_args())
