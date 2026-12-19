"""How reliable must a 20-variable suggestion be to justify excluding pairs?"""

import argparse
import csv
from pathlib import Path

import numpy as np

from .analyze import write
from .oracle_mlp import PROBS, STRENGTHS, block_data, tables
from .soft_pairs import squared_risk

P = 500
M = P * (P - 1) // 2
S = 20
CHANCE = S * (S - 1) / (2 * M)
RELIABILITIES = (CHANCE, 0.2, 0.8, 1.0)
METHODS = ("ignore", "hard", "assume80", "calibrated")
SIZES = (2048, 5000)
COUNT = 512


def hints(block, i, j):
    rng = np.random.default_rng([56547001, block])
    # Without loss of generality, J is the product of the first two columns.
    for include in [True, False]:
        selected = np.zeros(P, dtype=bool)
        if include:
            selected[:2] = True
            selected[2 + rng.choice(P - 2, S - 2, replace=False)] = True
        else:
            while True:
                selected[:] = False
                selected[rng.choice(P, S, replace=False)] = True
                if not selected[:2].all():
                    break
        yield selected[i] & selected[j]


def cue_risk(log_b, mean, subset, d, r):
    """Soft pair prior mass sums to r inside the list and 1-r outside it."""
    s = subset.sum()
    prior = np.where(subset, r / s, (1 - r) / (len(log_b) - s))
    score = prior * np.exp(log_b)
    beta = score * mean / (1.0 + score.sum())
    return max(squared_risk(beta, 0, d), 0.0)


def row_stats(signs, z, idx, subsets, d, lookups):
    n = len(z)
    score = (signs.T @ (z[:, None] * signs))[idx].astype(int)
    log_b = lookups[0][n + score]
    mean = lookups[1][n + score]
    # Integration by common random numbers over whether the cue is correct.
    cond = np.array(
        [
            [cue_risk(log_b, mean, subset, d, r) for r in RELIABILITIES]
            for subset in subsets
        ]
    )
    for j, r in enumerate(RELIABILITIES):
        risks = np.array([r, 1.0 - r]) @ cond
        yield {
            "reliability": r,
            "ignore": risks[0],
            "hard": risks[-1],
            "assume80": risks[2],
            "calibrated": risks[j],
        }


def generate(start, stop):
    idx = np.triu_indices(P, 1)
    for b in range(start, stop):
        sign, u, raw, _ = block_data(10000 + b, nmax=max(SIZES), nquery=0)
        subsets = tuple(hints(b, *idx))
        q = (raw[:, 0] * raw[:, 1]).astype(float)
        for n in SIZES:
            lookups = tables(n, tuple(STRENGTHS[1:]))
            for d in STRENGTHS:
                z = 2 * (u[:n] < 0.5 + 0.5 * d * sign * q[:n]).astype(np.float32) - 1
                for stats in row_stats(raw[:n], z, idx, subsets, sign * d, lookups):
                    yield dict(block=b, n=n, d=d, **stats)


def run(root, part, parts):
    path = root / f"cue_{part}_{parts}.csv"
    tmp = path.with_suffix(".tmp")
    start = COUNT * part // parts
    stop = COUNT * (part + 1) // parts
    with tmp.open("w") as f:
        writer = None
        for row in generate(start, stop):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            if (
                row["block"] % 20 == 0
                and row["n"] == SIZES[-1]
                and row["d"] == STRENGTHS[-1]
                and row["reliability"] == 1
            ):
                f.flush()
                print(row["block"], flush=True)
    tmp.replace(path)


def summary(root):
    import pandas as pd

    df = pd.concat(
        [
            pd.read_csv(p, float_precision="round_trip")
            for p in sorted(root.glob("cue_[0-9]*_[0-9]*.csv"))
        ]
    )
    if (
        len(df) != COUNT * len(SIZES) * len(STRENGTHS) * len(RELIABILITIES)
        or df.duplicated(["block", "n", "d", "reliability"]).any()
        or set(df.block) != set(range(COUNT))
    ):
        raise ValueError("incomplete simulation")
    draws = (
        np.random.default_rng(486125).multinomial(
            COUNT, np.full(COUNT, 1 / COUNT), size=5000
        )
        / COUNT
    )
    output = []
    for (n, r), g in df.groupby(["n", "reliability"]):
        data = (
            g.sort_values(["block", "d"])[list(METHODS)]
            .to_numpy()
            .reshape(COUNT, len(STRENGTHS), -1)
        )
        for j, d in enumerate([*STRENGTHS, "mixture"]):
            err = data[:, j] if d != "mixture" else PROBS @ data
            scale = np.sqrt(err.mean(0)) * 100
            boot = np.sqrt(draws @ err) * 100
            for k, name in enumerate(METHODS):
                delta = boot[:, k] - boot[:, -1]
                lo, hi = np.quantile(delta, [0.025, 0.975])
                output.append(
                    {
                        "n": n,
                        "reliability": r,
                        "d": d,
                        "method": name,
                        "rmse": scale[k],
                        "vs_calibrated": scale[k] - scale[-1],
                        "lower": lo,
                        "upper": hi,
                    }
                )
    write(root / "cue_summary.csv", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("part", nargs="?", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("expected part in range")
    folder = args.root / "theory"
    if args.summary:
        summary(folder)
    else:
        run(folder, args.part, args.parts)
