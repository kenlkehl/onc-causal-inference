"""Directly compare an oracle-nuisance neural R regression with exact Bayes.

Run after the plan in docs/pfn_estimator_mlp_design_2026-12-18.md. These are
separate synthetic cohorts. The sign, active features and strength are hidden
unless the comparator is explicitly an oracle.
"""

import argparse
import csv
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy.special import logsumexp
from scipy.stats import binom

from .analyze import write
from .mlp import EPOCHS, effect
from .run import digest_file
from .soft_pairs import squared_risk

SIZES = ((2048, 32), (2048, 500), (5000, 32), (5000, 500), (20000, 500))
STRENGTHS = (0.0, 0.036, 0.08, 0.12)
METHODS = (
    "zero",
    "raw",
    "append",
    "compact",
    "bayes",
    "known_pair",
    "known_size",
    "shrink",
)
BLOCKS = 96
PROBS = np.array([0.5, 1 / 6, 1 / 6, 1 / 6])


@lru_cache
def tables(n, amplitudes):
    """Log evidence against no effect and signed conditional mean given a pair."""
    s = np.arange(-n, n + 1)[:, None]
    d = np.r_[amplitudes, -np.array(amplitudes)][None, :]
    ratios = n / 2 * np.log1p(-d * d) + s * np.arctanh(d)
    den = logsumexp(ratios, axis=1)
    return den - np.log(d.size), (np.exp(ratios - den[:, None]) * d).sum(1)


def coefficients(score, n, amplitudes, null):
    logbf, mean = tables(n, tuple(amplitudes))
    mass = logbf[score + n]
    conditional = mean[score + n]
    base = np.log(len(score) * null / (1 - null)) if null else -np.inf
    norm = np.logaddexp(base, logsumexp(mass))
    return np.exp(mass - norm) * conditional, mass, conditional


def exact(x, z, idx, key, d):
    n = len(z)
    score = (x.T @ (x * z[:, None]))[idx].astype(int)
    beta, logbf, est = coefficients(score, n, STRENGTHS[1:], 0.5)
    pair = est[key] * np.exp(logbf[key] - np.logaddexp(0.0, logbf[key]))
    given, log_cond, local = coefficients(score, n, [abs(d)], 0.0)
    # Each term only uses its own score and a prior probability of 1/M.
    shrink = local * np.exp(log_cond - np.logaddexp(np.log(len(score) - 1), log_cond))
    results = {
        "zero": float(d * d),
        "bayes": squared_risk(beta, key, d),
        "known_pair": float((d - pair) ** 2),
        "known_size": squared_risk(given, key, d),
        "shrink": squared_risk(shrink, key, d),
    }
    return {k: max(v, 0.0) for k, v in results.items()} | {
        "posterior_energy": float(beta @ beta),
        "correct_slot": float(np.sign(d) * beta[key]),
        "known_size_energy": float(given @ given),
    }


def envelope(n, p, d):
    """Performance bracket with known amplitude and unknown signed pair.

    The lower endpoint is the gain of the separable posterior shrinker.
    The upper endpoint uses a size-1/[p(p-1)] test against the null.
    """
    if d <= 0 or p < 3:
        raise ValueError("need a positive amplitude and at least three features")
    alternatives = p * (p - 1)
    indices = np.arange(n + 1)
    logbf, conditional = tables(n, (d,))
    bf = logbf[2 * indices]
    b = (
        conditional[2 * indices]
        * np.exp(bf - np.logaddexp(np.log(alternatives / 2 - 1), bf))
        / d
    )
    hit = (1 + d) / 2
    lower = b @ binom.pmf(indices, n, hit)
    k = binom.isf(1 / alternatives, n, 0.5)
    weight = (1 / alternatives - binom.sf(k, n, 0.5)) / binom.pmf(k, n, 0.5)
    if not -1e-8 <= weight <= 1 + 1e-8:
        raise ValueError("invalid randomization probability")
    upper = binom.sf(k, n, hit) + weight * binom.pmf(k, n, hit)
    if not -1e-8 <= lower <= upper + 1e-8 <= 1.000001:
        raise ValueError("invalid bracket")
    return float(lower), float(upper)


def block_data(block, nmax=20000, pmax=500, nquery=1024):
    rng = np.random.default_rng([88661138, block])
    sign = rng.choice([-1.0, 1.0])
    u = rng.random(nmax)
    x = (
        2 * rng.integers(0, 2, (nmax + nquery, pmax), dtype=np.int8).astype(np.float32)
        - 1
    )
    return sign, u, x[:nmax], x[nmax:]


def neural(x, z, query, target, seed, epochs):
    # r_i=1, s_i=Z_i has the same minimizer as the known e=m=.5 R-loss.
    tau, early = effect(
        x,
        np.ones(len(z)),
        z.astype(float),
        query,
        known_zero=True,
        seed=seed,
        checkpoints=epochs,
    )
    return np.mean((tau - target) ** 2), np.mean(early), np.mean(np.asarray(early) == 0)


def block_rows(block, sizes=SIZES, strengths=STRENGTHS, epochs=EPOCHS):
    sign, u, raw, queries = block_data(
        block, max(n for n, _ in sizes), max(p for _, p in sizes)
    )
    query_product = queries[:, 0] * queries[:, 1]
    compact = {}
    for n, p in sizes:
        order = np.random.default_rng([88661139, block, p]).permutation(p)
        x = np.ascontiguousarray(raw[:n, order])
        future = np.ascontiguousarray(queries[:, order])
        q = raw[:n, 0] * raw[:n, 1]
        ij = np.triu_indices(p, 1)
        key = int(np.flatnonzero((order[ij[0]] < 2) & (order[ij[1]] < 2))[0])
        seed = 13431920 + block * 3
        augmented_x = np.column_stack([x, q])
        augmented_q = np.column_stack([future, query_product])
        for amplitude in strengths:
            d = amplitude * sign
            z = 2 * (u[:n] < 0.5 + 0.5 * d * q.astype(float)).astype(np.float32) - 1
            truth = d * query_product.astype(float)
            row = dict(block=block, n=n, p=p, d=amplitude, **exact(x, z, ij, key, d))
            if (n, d) not in compact:
                compact[n, d] = neural(
                    raw[:n, :2], z, queries[:, :2], truth, seed, epochs
                )
            for label, result in (
                ("raw", neural(x, z, future, truth, seed, epochs)),
                ("append", neural(augmented_x, z, augmented_q, truth, seed, epochs)),
                ("compact", compact[n, d]),
            ):
                row[label], row[label + "_epochs"], row[label + "_zero"] = result
            yield row


def run(root, part, parts):
    folder = root / "oracle_mlp"
    folder.mkdir(exist_ok=True, parents=True)
    hashes = digest_file(__file__) + digest_file(Path(__file__).with_name("mlp.py"))
    start = time.monotonic()
    for b in range(part, BLOCKS, parts):
        path = folder / f"block_{b}.csv"
        if path.exists():
            with path.open() as f:
                rows = list(csv.DictReader(f))
            if len(rows) != len(SIZES) * len(STRENGTHS) or any(
                r["hashes"] != hashes or int(r["block"]) != b for r in rows
            ):
                raise ValueError("different recovery inputs")
            continue
        print("starting", b, round(time.monotonic() - start, 1), flush=True)
        rows = []
        for row in block_rows(b):
            print(
                b,
                row["n"],
                row["p"],
                row["d"],
                round(time.monotonic() - start, 1),
                flush=True,
            )
            rows.append(dict(row, hashes=hashes))
        tmp = path.with_suffix(".tmp")
        write(tmp, rows)
        tmp.replace(path)
    print("done", part, round(time.monotonic() - start, 1), flush=True)


def summarize(root, blocks=BLOCKS):
    import pandas as pd

    folder = root / "oracle_mlp"
    data = pd.concat(
        [pd.read_csv(folder / f"block_{b}.csv") for b in range(blocks)],
        ignore_index=True,
    )
    if (
        len(data) != blocks * len(SIZES) * len(STRENGTHS)
        or data.duplicated(["block", "n", "p", "d"]).any()
        or data.hashes.nunique() != 1
        or set(data.block) != set(range(blocks))
    ):
        raise ValueError("incomplete simulation")
    methods = list(METHODS)
    draws = (
        np.random.default_rng(486124).multinomial(
            blocks, np.full(blocks, 1 / blocks), size=5000
        )
        / blocks
    )
    out = []
    for n, p in SIZES:
        chosen = data[(data.n == n) & (data.p == p)].sort_values(["block", "d"])
        if not np.array_equal(chosen.d.to_numpy(), np.tile(STRENGTHS, blocks)):
            raise ValueError("bad strengths")
        err = chosen[methods].to_numpy().reshape(blocks, -1, len(methods))
        for j, label in enumerate([*STRENGTHS, "mixture"]):
            block_errors = err[:, j] if label != "mixture" else (PROBS @ err)
            boot = np.sqrt(draws @ block_errors) * 100
            point = block_errors.mean(0)
            gain = (
                100 * (1 - point / point[0])
                if point[0]
                else np.full(len(methods), np.nan)
            )
            for k, name in enumerate(methods):
                lo, hi = np.quantile(boot[:, k], [0.025, 0.975])
                delta = boot[:, k] - boot[:, methods.index("bayes")]
                lower, upper = np.quantile(delta, [0.025, 0.975])
                out.append(
                    {
                        "n": n,
                        "p": p,
                        "d": label,
                        "method": name,
                        "blocks": blocks,
                        "rmse": 100 * np.sqrt(point[k]),
                        "gain": gain[k],
                        "lo": lo,
                        "hi": hi,
                        "vs_posterior_lower": lower,
                        "vs_posterior_upper": upper,
                    }
                )
    write(folder / "oracle_summary.csv", out)
    design = []
    for n, p in (*SIZES, (2048, 5000)):
        for d in STRENGTHS[1:] if p < 5000 else [0.20]:
            a, b = envelope(n, p, d)
            design.append({"n": n, "p": p, "d": d, "lower": 100 * a, "upper": 100 * b})
    write(folder / "bounds.csv", design)
    data.drop(columns=["block", "hashes"]).groupby(["n", "p", "d"]).mean().to_csv(
        folder / "diagnostics.csv"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("part", type=int, nargs="?", default=0)
    parser.add_argument("--parts", type=int, default=4)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("expected part in range")
    torch.set_num_threads(1)
    if args.summary:
        summarize(args.root)
    else:
        run(args.root, args.part, args.parts)
