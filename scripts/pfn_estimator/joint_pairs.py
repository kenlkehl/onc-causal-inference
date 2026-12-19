"""Exact soft selection for a binary observational model with one possible joint feature.

Treatment and outcome probabilities have conjugate priors, with partitions
of the 2 x 2 treatment and product table. See the theory report for assumptions.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.special import betaln, gammaln

from .analyze import write

# Entries: treatment coefficient(s), prognostic coefficient(s), ATE, modifier coefficient(s).
# The second product uses a disjoint pair. Designs with two products stress misspecification.
LAWS = {
    "flat": ((0.0, 0.0), (0.0, 0.0), 0.0, (0.0, 0.0)),
    "prognostic": ((0.0, 0.0), (0.135, 0.0), 0.0, (0.0, 0.0)),
    "instrument": ((0.30, 0.0), (0.0, 0.0), 0.0, (0.0, 0.0)),
    "confounder": ((0.30, 0.0), (0.135, 0.0), 0.0, (0.0, 0.0)),
    "moderate_confounder": ((0.10, 0.0), (0.08, 0.0), 0.0, (0.0, 0.0)),
    "weak_confounder": ((0.06, 0.0), (0.05, 0.0), 0.0, (0.0, 0.0)),
    "confounded_constant": ((0.30, 0.0), (0.135, 0.0), 0.08, (0.0, 0.0)),
    "pure_modifier": ((0.0, 0.0), (0.0, 0.0), 0.0, (0.12, 0.0)),
    "shared": ((0.30, 0.0), (0.135, 0.0), 0.0, (0.12, 0.0)),
    "split": ((0.30, 0.0), (0.0, 0.135), 0.0, (0.0, 0.12)),
    "dual": ((0.14, 0.14), (0.10, 0.10), 0.0, (0.0, 0.0)),
}
PARTITIONS = (
    (0, 0, 0, 0),
    (0, 0, 1, 1),
    (0, 1, 0, 1),
    (0, 1, 2, 2),
    (0, 0, 1, 2),
    (0, 1, 2, 3),
)
OUTCOME_PRIOR = (0.35, 0.20, 0.20, 0.075, 0.075, 0.10)
ASSIGNMENT_PRIOR = 0.30


def counts(x, t, y, indices):
    """All four cell sizes and successes per pair without forming N by P^2."""
    cells = []
    for arm in (0, 1):
        z = x[t == arm]

        def both(bits):
            signed = (bits.T @ bits)[indices].astype(np.int64)
            pos = (len(bits) + signed) // 2
            return np.stack([len(bits) - pos, pos])

        cells.append((both(z), both(x[(t == arm) & (y == 1)])))
    return tuple(np.vstack(part) for part in zip(*cells, strict=True))


def evidence(n, s):
    """Integrated log likelihoods for assignment and six outcome partitions.

    n and s each have four rows, with the product sign changing faster than
    treatment. The posterior mean CATE is intercept + slope * product.
    """
    total = int(n[:, 0].sum())
    top = gammaln(2.0 + np.arange(total + 1))
    bottom = gammaln(4.0 + np.arange(total + 1)) + betaln(2, 2)

    def logp(count, success):
        return top[success] + top[count - success] - bottom[count]

    # Relative link evidence for treatment. Beta(2,2) probabilities are
    # shared across both signs under independence, separate otherwise.
    log_t = logp(n[:2] + n[2:], n[2:]).sum(0) - logp(total, n[2:, 0].sum())
    log_y = []
    intercept = []
    slope = []
    cache = {}
    for part in PARTITIONS:
        ll = 0.0
        mu = []
        for label in range(max(part) + 1):
            use = np.flatnonzero(np.array(part) == label)
            key = tuple(use)
            if key not in cache:
                nn = n[use].sum(axis=0)
                ss = s[use].sum(axis=0)
                cache[key] = (logp(nn, ss), (ss + 2) / (nn + 4))
            log, mean = cache[key]
            ll = ll + log
            mu.append(mean)
        log_y.append(ll)
        negative = mu[part[2]] - mu[part[0]]
        positive = mu[part[3]] - mu[part[1]]
        intercept.append((positive + negative) / 2)
        slope.append((positive - negative) / 2)
    return log_t, np.array(log_y), np.asarray(intercept), np.asarray(slope)


def posterior(log_t, log_y, intercept, slope, *, use_assignment=True, universe=None):
    """Normalize the explicit no-pair case once across the full pair universe."""
    m = len(log_t) if universe is None else universe
    terms = log_y + np.log(OUTCOME_PRIOR)[:, None]
    # Pair inactive in both models. Outcomes may still have a main effect.
    baseline = terms[:2, 0].copy()
    if use_assignment:
        active = log_t + np.log(ASSIGNMENT_PRIOR / (1 - ASSIGNMENT_PRIOR))
        terms[:2] += active
        terms[2:] += np.logaddexp(active, 0.0)
    else:
        terms[:2] = -np.inf
    # Scale all joint masses together. Each proposed identity had prior 1/M.
    terms -= np.log(m)
    center = max(baseline.max(), terms.max())
    null = np.exp(baseline - center)
    alt = np.exp(terms - center)
    normal = null.sum() + alt.sum()
    no_pair = null.sum() / normal
    null_mean = float(null @ intercept[:2, 0] / normal)
    mass = alt.sum(axis=0) / normal
    means = (alt * intercept).sum(axis=0) / normal
    betas = (alt * slope).sum(axis=0) / normal
    return no_pair, null_mean, mass, means, betas


def predict(x, t, y, ij):
    n, s = counts(x, t, y, ij)
    stats = evidence(n, s)
    null, c0, mass, means, beta = posterior(*stats)
    center = c0 + means.sum()
    chosen = np.argmax(mass)
    if mass[chosen] > null:
        map_beta = np.zeros_like(beta)
        map_beta[chosen] = beta[chosen] / mass[chosen]
        map_center = means[chosen] / mass[chosen]
    else:
        map_center = c0 / null
        map_beta = np.zeros_like(beta)
    scores = []
    for v in (t, y):
        scores.append(abs((v - v.mean()) @ x) / (v.std() + 1.0e-8))
    chosen_cols = np.argpartition(np.maximum(*scores), -20)[-20:]
    mask = np.zeros(x.shape[1], dtype=bool)
    mask[chosen_cols] = True
    keep = mask[ij[0]] & mask[ij[1]]
    # Restricting the posterior to selected pairs is safe numerically even
    # when evidence for an excluded pair was so strong that 'null' underflows.
    restricted = [z[..., keep] for z in stats]
    tscore, yscore, a, b = restricted
    # Adjust the prior on pair-specific alternatives by the restricted fraction
    # through a direct normalization with the original number of pairs.
    _, mc, _, mm, mb = posterior(tscore, yscore, a, b, universe=len(mass))
    partial = np.zeros_like(beta)
    partial[keep] = mb
    _, oc, _, om, ob = posterior(*stats, use_assignment=False)
    crude = y[t == 1].mean() - y[t == 0].mean()
    fits = {
        "crude": (crude, np.zeros_like(beta)),
        "marginal20": (mc + mm.sum(), partial),
        "outcome_only": (oc + om.sum(), ob),
        "map": (map_center, map_beta),
        "full": (center, beta),
    }
    top = np.argpartition(np.abs(beta), -32)[-32:]
    top = top[np.argsort(-np.abs(beta[top]))]
    for k in (1, 32):
        narrow = np.zeros_like(beta)
        narrow[top[:k]] = beta[top[:k]]
        fits["keep" + str(k)] = (center, narrow)
    return fits, null, mass


def blocks(start, stop, p=500, n=2048, *, laws=LAWS, predictor=predict):
    ij = np.triu_indices(p, 1)
    for block in range(start, stop):
        rng = np.random.default_rng([7188433, block])
        x = 2 * rng.integers(0, 2, (n, p), dtype=np.int8).astype(np.float32) - 1
        cols = np.sort(rng.choice(p, 4, replace=False).reshape(2, 2), axis=1)
        keys = np.array(
            [int(np.flatnonzero((ij[0] == a) & (ij[1] == b))[0]) for a, b in cols]
        )
        pair = x[:, cols[:, 0]] * x[:, cols[:, 1]]
        u, v = rng.random((2, n))
        for law, (prop, base, ate, eff) in laws.items():
            t = (u < 0.5 + pair @ prop).astype(np.int8)
            y = (v < 0.43 + pair @ base + t * (ate + pair @ eff)).astype(np.int8)
            fits, null, mass = predictor(x, t, y, ij)
            for method, (center, beta) in fits.items():
                err = beta.copy()
                err[keys] -= eff
                yield {
                    "block": block,
                    "law": law,
                    "method": method,
                    "bias": center - ate,
                    "mse": (center - ate) ** 2 + err @ err,
                    "pvar": beta @ beta,
                    "cmse": err @ err,
                    "null_mass": null,
                    "mass1": mass[keys[0]],
                    "mass2": mass[keys[1]],
                }


def fit(root, start, stop):
    path = root / f"observational_{start}_{stop}.csv"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        writer = None
        for r in blocks(start, stop):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=r)
                writer.writeheader()
            writer.writerow(r)
            if r["law"] == "dual" and r["method"] == "keep32" and r["block"] % 10 == 0:
                print(r["block"], flush=True)
                f.flush()
    tmp.replace(path)


def summarize(root, count):
    import pandas as pd

    data = pd.concat(
        [pd.read_csv(p) for p in sorted(root.glob("observational_[0-9]*_[0-9]*.csv"))]
    )
    if (
        len(data) != count * len(LAWS) * 7
        or data.duplicated(["block", "law", "method"]).any()
        or set(data.block) != set(range(count))
    ):
        raise ValueError("incomplete or duplicated simulations")
    draws = (
        np.random.default_rng(1772).multinomial(
            count, np.full(count, 1 / count), size=5000
        )
        / count
    )
    rows = []
    for law, group in data.groupby("law"):
        base = group[group.method == "full"].sort_values("block")
        for method, g in group.groupby("method"):
            r = g.sort_values("block")
            diff = 100 * (
                np.sqrt(draws @ r.mse.to_numpy()) - np.sqrt(draws @ base.mse.to_numpy())
            )
            lo, hi = np.quantile(diff, [0.025, 0.975])
            rows.append(
                {
                    "law": law,
                    "method": method,
                    "bias": 100 * r.bias.mean(),
                    "cate": 100 * np.sqrt(r.mse.mean()),
                    "pred_sd": 100 * np.sqrt(r.pvar.mean()),
                    "within": 100 * np.sqrt(r.cmse.mean()),
                    "vs_full": 100 * (np.sqrt(r.mse.mean()) - np.sqrt(base.mse.mean())),
                    "lower": lo,
                    "upper": hi,
                    "null_mass": r.null_mass.mean(),
                    "mass1": r.mass1.mean(),
                    "mass2": r.mass2.mean(),
                }
            )
    write(root / "observational_summary.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=300)
    p.add_argument("--summary", action="store_true")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.summary:
        summarize(args.out, args.stop)
    else:
        fit(args.out, args.start, args.stop)
