"""Follow-up to the joint binary stress test, on independent seed blocks.

Compare a shared pair, tasks with independent pairs, and a mixture adding
a two-product model. The last term uses truncated model evidence.
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from scipy.special import betaln, expit, logsumexp, softmax

from .analyze import write
from .joint_pairs import (
    ASSIGNMENT_PRIOR,
    LAWS,
    OUTCOME_PRIOR,
    blocks,
    counts,
    evidence,
    posterior,
)

EXTRA = {
    "dual_constant": ((0.14, 0.14), (0.10, 0.10), 0.08, (0.0, 0.0)),
    "dual_modifier": ((0.14, 0.14), (0.10, 0.10), 0.0, (0.12, 0.0)),
}


def pair_combinations(x, t, y, ij, selected):
    """Data summaries and log evidence for all disjoint pair pairs on the list."""
    a, b = np.triu_indices(len(selected), 1)
    q = selected[a]
    r = selected[b]
    features = np.sort(
        np.stack([ij[0][q], ij[1][q], ij[0][r], ij[1][r]], axis=1), axis=1
    )
    ok = np.all(np.diff(features, axis=1) > 0, axis=1)
    a, b = a[ok], b[ok]
    # Aggregate repeated four-way products from different pairings exactly.
    _, which = np.unique(features[ok], return_inverse=True, axis=0)
    z = (x[:, ij[0][selected]] * x[:, ij[1][selected]] > 0).astype(float)

    def cells(rows):
        vals = z[rows]
        joint = (vals.T @ vals)[a, b]
        pos = vals.sum(0)
        return np.stack(
            [len(vals) - pos[a] - pos[b] + joint, pos[a] - joint, pos[b] - joint, joint]
        )

    def l(n, s):
        return betaln(2 + s, 2 + n - s) - betaln(2, 2)

    n0, n1 = cells(t == 0), cells(t == 1)
    s0, s1 = cells((t == 0) & (y == 1)), cells((t == 1) & (y == 1))
    n = n0 + n1
    lt = l(n, n1).sum(0) - l(len(t), t.sum())
    prognostic = l(n, s0 + s1).sum(0)
    saturated = (l(n0, s0) + l(n1, s1)).sum(0)
    ly = np.logaddexp(prognostic, saturated) - np.log(2) - l(len(y), y.sum())
    # Average over common and distinct arms, then use the Walsh coefficients.
    tau = ((s1 + 2) / (n1 + 4) - (s0 + 2) / (n0 + 4)) * expit(saturated - prognostic)
    walsh = np.array([[1, 1, 1, 1], [-1, 1, -1, 1], [-1, -1, 1, 1], [1, -1, -1, 1]]) / 4
    coefs = walsh @ tau
    # Three pairings for every subset of four distinct variables.
    score = lt + ly - np.log(3 * math.comb(x.shape[1], 4))
    return a, b, which, score, coefs


def mixture(x, t, y, ij, budgets=(8, 32)):
    stats = evidence(*counts(x, t, y, ij))
    link, outcome, _, _ = stats
    m = len(link)
    null, c0, mass, cj, beta = posterior(*stats)
    _, y0, _, yj, ybeta = posterior(*stats, use_assignment=False)
    single = c0 + cj.sum()
    separate = y0 + yj.sum()
    le = np.logaddexp(np.log(1 - ASSIGNMENT_PRIOR), np.log(ASSIGNMENT_PRIOR) + link)
    ly = logsumexp(outcome + np.log(OUTCOME_PRIOR)[:, None], axis=0) - outcome[0]
    log_shared = logsumexp(le + ly) - np.log(m)
    log_split = logsumexp(le) + logsumexp(ly) - 2 * np.log(m)
    fits = {"shared": (single, beta), "independent": (separate, ybeta)}
    w = expit(log_shared - log_split)
    fits["one_each"] = (w * single + (1 - w) * separate, w * beta + (1 - w) * ybeta)

    def strongest(scores):
        k = min(m, max(budgets))
        index = np.argpartition(scores, -k)[-k:]
        return index[np.argsort(-scores[index])]

    top = np.stack([strongest(s) for s in (le, ly, le + ly)])
    selected = np.unique(top)
    i, j, keys, score, coef = pair_combinations(x, t, y, ij, selected)
    for k in budgets:
        retain = np.isin(selected, top[:, :k])
        valid = retain[i] & retain[j]
        weights = softmax(np.r_[log_shared, log_split, np.where(valid, score, -np.inf)])
        u, v = weights[:2]
        h = weights[2:]
        center = u * single + v * separate + h @ coef[0]
        b = u * beta + v * ybeta
        np.add.at(b, selected[i], h * coef[1])
        np.add.at(b, selected[j], h * coef[2])
        higher = np.bincount(keys, weights=h * coef[3])
        fits["multiple" + str(k)] = (center, np.r_[b, higher])
    # The block generator's extra diagnostics are for the one-pair model.
    return fits, null, mass


def run(root, start, stop):
    path = root / f"multiple_{start}_{stop}.csv"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        stream = blocks(start, stop, laws={**LAWS, **EXTRA}, predictor=mixture)
        writer = None
        for r in stream:
            for k in ("mass1", "mass2", "null_mass"):
                del r[k]
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=r)
                writer.writeheader()
            writer.writerow(r)
            if (
                r["law"] == "dual_modifier"
                and r["method"] == "multiple32"
                and r["block"] % 10 == 0
            ):
                f.flush()
                print(r["block"], flush=True)
    tmp.replace(path)


def summarize(root):
    import pandas as pd

    data = pd.concat(
        [pd.read_csv(p) for p in sorted(root.glob("multiple_[0-9]*_[0-9]*.csv"))]
    )
    if (
        len(data) != 300 * (len(LAWS) + len(EXTRA)) * 5
        or data.duplicated(["block", "law", "method"]).any()
        or set(data.block) != set(range(300, 600))
    ):
        raise ValueError("incomplete or duplicated simulations")
    draws = (
        np.random.default_rng(89).multinomial(300, np.full(300, 1 / 300), size=5000)
        / 300
    )
    rows = []
    for law, group in data.groupby("law"):
        base = group[group.method == "shared"].sort_values("block")
        for method, g in group.groupby("method"):
            r = g.sort_values("block")
            delta = 100 * (
                np.sqrt(draws @ r.mse.to_numpy()) - np.sqrt(draws @ base.mse.to_numpy())
            )
            lo, hi = np.quantile(delta, [0.025, 0.975])
            rows.append(
                {
                    "law": law,
                    "method": method,
                    "bias": 100 * r.bias.mean(),
                    "cate": 100 * np.sqrt(r.mse.mean()),
                    "within": 100 * np.sqrt(r.cmse.mean()),
                    "pred_sd": 100 * np.sqrt(r.pvar.mean()),
                    "vs_shared": 100
                    * (np.sqrt(r.mse.mean()) - np.sqrt(base.mse.mean())),
                    "lower": lo,
                    "upper": hi,
                }
            )
    write(root / "multiple_summary.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--start", type=int, default=300)
    p.add_argument("--stop", type=int, default=600)
    p.add_argument("--summary", action="store_true")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.summary:
        summarize(args.out)
    else:
        run(args.out, args.start, args.stop)
