"""Exact prediction risk for a randomized study with one possible interaction.

See docs/pfn_soft_pair_design_2026-12-18.md. No network weights are involved.
Control outcomes have the same known likelihood in every hypothesis and cancel.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from .analyze import write

SIZES = (1280, 2048, 5000)
AMPLITUDES = (0.036, 0.06, 0.08, 0.12)
METHODS = (
    "zero",
    "marginal20",
    "threshold",
    "map",
    "no_null",
    "full",
    "keep1",
    "keep8",
    "keep32",
    "renorm32",
    "oracle_pair",
)


def likelihood(n, amplitudes=AMPLITUDES):
    """Marginal likelihood relative to no effect and posterior mean given a pair."""
    s = np.arange(-n, n + 1)[:, None]
    d = np.r_[amplitudes, -np.asarray(amplitudes)][None, :]
    loglr = 0.5 * n * np.log1p(-4 * d * d) + s * np.arctanh(2 * d)
    evidence = logsumexp(loglr, axis=1)
    effect = (np.exp(loglr - evidence[:, None]) * d).sum(1)
    return np.exp(evidence - np.log(d.size)), effect


def squared_risk(beta, key, truth):
    """The Walsh products are orthonormal. No finite query sampling noise."""
    return float(np.sum(beta * beta) - 2 * truth * beta[key] + truth**2)


def compare(x, response, indices, key, d, tables):
    n, p = x.shape
    i, j = indices
    m = len(i)
    z = response[:, None] * x
    scores = (x.T @ z)[i, j].astype(int)
    bf, means = tables
    evidence = bf[scores + n]
    cond = means[scores + n]
    norm = evidence.sum() + m
    beta = evidence * cond / norm
    null = m / norm
    marginal = np.abs(z.sum(axis=0))
    selected = np.zeros(p, dtype=bool)
    selected[np.argpartition(marginal, -20)[-20:]] = True
    keep = selected[i] & selected[j]
    top = np.argpartition(np.abs(beta), -32)[-32:]
    top = top[np.argsort(-np.abs(beta[top]))]
    best = top[0]
    map_active = evidence[best] > m
    threshold = abs(scores[best]) > np.sqrt(2 * n * np.log(2 * m / 0.01))
    risks = {}

    def single(value):
        return float(value**2 - 2 * d * value * (key == best) + d**2)

    def truncated(rows, scale=1.0):
        b = beta[rows] * scale
        hits = bool(rows[key]) if rows.dtype == bool else key in rows
        return float(b @ b - 2 * d * beta[key] * scale * hits + d**2)

    risks["zero"] = d * d
    risks["marginal20"] = truncated(keep, norm / (m + evidence[keep].sum()))
    risks["threshold"] = single(scores[best] / (2 * n) * threshold)
    risks["map"] = single(cond[best] * map_active)
    risks["no_null"] = squared_risk(beta * norm / evidence.sum(), key, d)
    risks["full"] = squared_risk(beta, key, d)
    for k in (1, 8, 32):
        risks["keep" + str(k)] = truncated(top[:k])
    risks["renorm32"] = truncated(top, norm / (m + evidence[top].sum()))
    # A privileged comparator observes the pair identity, with the same null prior.
    oracle = cond[key] * evidence[key] / (1 + evidence[key])
    risks["oracle_pair"] = float((d - oracle) ** 2)
    return dict(
        **risks,
        in_marginal=int(keep[key]),
        in_top1=int(key == best),
        in_top32=int(key in top),
        mapped=int(map_active),
        crossed=int(threshold),
        null_mass=float(null),
        true_mass=float(evidence[key] / norm),
        beta_corrected=float(beta[key] * np.sign(d)),
        omitted1=float((beta @ beta) - beta[best] ** 2),
        omitted32=float((beta @ beta) - beta[top] @ beta[top]),
        tail32=float((evidence.sum() - evidence[top].sum()) / norm),
    )


def blocks(start, stop, p=500, sizes=SIZES):
    ij = np.triu_indices(p, k=1)
    tables = {n: likelihood(n // 2) for n in sizes}
    for block in range(start, stop):
        rng = np.random.default_rng([18937061, block])
        key = int(rng.integers(len(ij[0])))
        sign = rng.choice([-1, 1])
        x = (
            2
            * rng.integers(0, 2, (max(sizes) // 2, p), dtype=np.int8).astype(np.float32)
            - 1
        )
        q = x[:, ij[0][key]] * x[:, ij[1][key]]
        uniform = rng.random(len(x))
        for size in sizes:
            n = size // 2
            for a in (0.0, *AMPLITUDES):
                d = a * sign
                r = (
                    2 * (uniform[:n] < 0.5 + d * q[:n].astype(float)).astype(np.float32)
                    - 1
                )
                stats = compare(x[:n], r, ij, key, d, tables[size])
                yield dict(block=block, n=size, truth=a, **stats)


def fit(root, start, stop):
    target = root / f"soft_{start}_{stop}.csv"
    tmp = target.with_suffix(".tmp")
    with tmp.open("w") as f:
        writer = None
        for row in blocks(start, stop):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            if (
                row["n"] == SIZES[-1]
                and row["truth"] == AMPLITUDES[-1]
                and row["block"] % 50 == 0
            ):
                print(row["block"], flush=True)
                f.flush()
    tmp.replace(target)


def summarize(root, expected):
    import pandas as pd

    rows = pd.concat(
        [pd.read_csv(p) for p in sorted(root.glob("soft_[0-9]*_[0-9]*.csv"))]
    )
    if (
        len(rows) != expected * len(SIZES) * 5
        or rows.duplicated(["block", "n", "truth"]).any()
        or set(rows.block) != set(range(expected))
    ):
        raise ValueError("missing or duplicated simulations")
    out = []
    draws = (
        np.random.default_rng(491).multinomial(
            expected, np.full(expected, 1 / expected), size=5000
        )
        / expected
    )
    for n, cases in rows.groupby("n"):
        by = cases.sort_values(["block", "truth"]).set_index(["block", "truth"])
        weighted = (
            by.mul(np.tile([0.5, 0.125, 0.125, 0.125, 0.125], expected), axis=0)
            .groupby(level=0)
            .sum()
        )
        for label, data in [("prior", weighted)] + [
            (str(a), g) for a, g in by.groupby(level=1)
        ]:
            err = data[list(METHODS)].to_numpy()
            boot = np.sqrt(np.maximum(draws @ err, 0.0)) * 100
            point = np.sqrt(np.maximum(err.mean(0), 0.0)) * 100
            reference = METHODS.index("full")
            for j, k in enumerate(METHODS):
                lo, hi = np.quantile(boot[:, j] - boot[:, reference], [0.025, 0.975])
                out.append(
                    {
                        "n": n,
                        "law": label,
                        "method": k,
                        "rmse": point[j],
                        "vs_full": point[j] - point[reference],
                        "lower": lo,
                        "upper": hi,
                    }
                )
    write(root / "soft_risk.csv", out)
    rows.groupby(["n", "truth"]).mean().drop(columns=[*METHODS, "block"]).to_csv(
        root / "soft_selection.csv"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=1000)
    p.add_argument("--summary", action="store_true")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.summary:
        summarize(args.out, args.stop)
    else:
        fit(args.out, args.start, args.stop)
