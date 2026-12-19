"""Diagnose interaction weighting in the clean binary comparison.

Only the evidence assigned to each product changes. All practical predictions
are fixed before matching the signal coordinates for the audit.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import logsumexp

from oci.evaluation.reference_features import reference_matrices
from scripts.evaluate_pfn_v5_pilot import controls

from . import classical
from .analyze import read, write
from .assignment import structural_key
from .bayes import log_factors
from .evaluate import fingerprint
from .panels import structural
from .prescreen import arm_contrasts

N = 2048
P = 500
SEEDS = tuple(range(641310, 641322)) + tuple(range(700530, 700578))
RULES = ("original", "difference", "arms", "symmetric_mix")


def families(seed):
    if seed < 700530:
        yield "treated", next(controls(seed))[1]
        return
    for meta, data in controls(seed):
        if meta["ot"] != "binary":
            continue
        key = meta["law"], meta["obs"]
        if key == ("pair", 0):
            yield "treated", data
            yield "symmetric", balanced(seed, data)
        elif key == ("weak", 0):
            yield "weak", data
        elif key == ("pair", 1):
            yield "observational", data
        elif key == ("null", 1):
            yield "single_null", data
    for meta, data in structural(seed):
        if meta["ot"] == "binary" and meta["law"] in (
            "confounder",
            "instrument",
            "prognostic",
        ):
            yield meta["law"], data


def balanced(seed, data):
    x, t, _, event, control, tau, unit = data
    rng = np.random.default_rng(seed)
    table = rng.integers(0, 2, (N + 128, P), dtype=np.int8)
    a, b, c = (2 * table[:N, :3].astype(float) - 1).T
    order = rng.permutation(P)
    u, v, _ = rng.random((3, N))
    np.testing.assert_array_equal(x[:N], table[:N, order])
    np.testing.assert_array_equal(t, u < 0.5)
    prob = 0.38 + 0.13 * a + 0.12 * (-1.0) ** seed * (t - 0.5) * b * c
    return x, t, v < prob, event, control - 0.5 * tau, tau, unit


def mixture(estimate, sampling, prior_sd):
    scale = np.array(prior_sd)[:, None] ** 2
    shrink = scale / (scale + sampling)
    loglike = 0.5 * (np.log1p(-shrink) + shrink * estimate**2 / sampling)
    normal = logsumexp(loglike, axis=0)
    return normal - np.log(len(scale)), estimate * np.sum(
        np.exp(loglike - normal) * shrink, axis=0
    )


def r_quantities(raw, r, s):
    """Reconstruct the original R scores for this complete binary design only."""
    x = reference_matrices(raw, raw[:1], 10.0)[0]
    width = x.shape[1]
    z = 2 * raw.astype(float) - 1
    if not np.all(z * z == 1) or width != z.shape[1]:
        raise ValueError("expected complete varying binary inputs")
    return design_quantities(x, z, r, s)


def design_quantities(x, z, r, s):
    """Score the original features and all pairwise products of the signs."""
    ij = np.triu_indices(z.shape[1], 1)
    w = r * r
    a = r @ s / w.sum()
    u = s - a * r
    score = r * u
    meat = score**2
    b = classical.bivariate_stats(z, w, score, meat, ij)
    wx, wx2, sx, vx, vx2 = [
        np.r_[x0, x1]
        for x0, x1 in zip(
            [w @ x, w @ (x * x), score @ x, meat @ x, meat @ (x * x)], b, strict=True
        )
    ]
    center = wx / w.sum()
    info = wx2 - wx * center
    if np.min(info) < 1.0e-8 * w.sum():
        raise ValueError("constant candidate")
    estimate = (sx - score.sum() * center) / info
    variance = np.mean(u * u)
    sampling = np.maximum(
        (vx2 - 2 * center * vx + center**2 * meat.sum()) / info**2, variance / info
    )
    evidence, coef = mixture(
        estimate, sampling, np.array([0.1, 0.3, 0.6]) * np.sqrt(variance)
    )
    return a, center, coef, evidence, estimate / np.sqrt(sampling), ij


def contrasts(raw, t, s, ij):
    y = (s - s.mean()) / s.std()
    arms = [arm_contrasts(raw[t == a], y[t == a], *ij) for a in (0, 1)]
    (b0, v0, ok0), (b1, v1, ok1) = arms
    if not (ok0 & ok1).all():
        raise ValueError("insufficient cell counts")
    return weight_factors(b0, v0, b1, v1)


def weight_factors(b0, v0, b1, v1):
    """Relative evidence for candidate pairs from within-arm slopes."""
    sizes = [0.15, 0.4, 0.8]
    difference = mixture(b1 - b0, v1 + v0, sizes)[0]
    factors = log_factors(*map(torch.as_tensor, [b0, b1, v0, v1])).numpy()
    alt = logsumexp(
        factors[:, 2:] + np.log(np.array([0.125, 0.125, 0.10]) / 0.35), axis=1
    )
    gamma = 0.75 / len(b0)
    null = np.logaddexp(0, np.log(gamma) + factors[:, 1]) - np.log1p(gamma)
    # Under midpoint zero, estimate d from (-d/2,+d/2) by precision weighting.
    var = 4 / (1 / v0 + 1 / v1)
    mean = var * 0.5 * (b1 / v1 - b0 / v0)
    symmetric = mixture(mean, var, sizes)[0]
    return {
        "difference": difference,
        "arms": alt - null,
        "symmetric_mix": np.logaddexp(alt, symmetric) - np.log(2.0) - null,
    }, (b0 / np.sqrt(v0), b1 / np.sqrt(v1), (b1 - b0) / np.sqrt(v0 + v1))


def audit(data, seed):
    x, t, y, _, mu, tau, unit = data
    raw, query = x[: len(t)], x[len(t) :]
    t, y = t.astype(float), y.astype(float)
    tr, yr, arm = classical.residuals(raw, t, y, None, query)
    r, s = tr[1], yr[1]
    ref_x, ref_q = reference_matrices(raw, query, 10.0)
    _, ref = classical.soft_effect(raw, query, ref_x, ref_q, r, s)
    intercept, center, coefficient, logbf, zr, ij = r_quantities(raw, r, s)
    width = raw.shape[1]
    pairs = len(ij[0])
    vals, zs = contrasts(raw, t, s, ij)
    zq = 2 * query.astype(float) - 1

    def predict(beta):
        w = np.zeros((width, width))
        w[ij] = beta[width:]
        effect = (
            intercept
            - beta @ center
            + ref_q @ beta[:width]
            + np.sum((zq @ w) * zq, axis=1)
        )
        return effect, classical.reconstruct("binary", arm[1], effect)

    result = {}
    for name in RULES:
        pair = logbf[width:] if name == "original" else vals[name]
        logits = np.r_[
            logbf[:width] + np.log(0.25 / width), pair + np.log(0.25 / pairs)
        ]
        prob = np.exp(logits - np.logaddexp(np.log(0.50), logsumexp(logits)))
        effect, means = predict(coefficient * prob)
        if name == "original":
            np.testing.assert_allclose(effect, ref, rtol=1.0e-6, atol=1.0e-9)
        result[name] = (means, prob[width:], pair)
    # Identify the generating pair after fixing all fitted-model predictions.
    j, k = sorted(structural_key(seed, len(t), width))
    [slot] = np.flatnonzero((ij[0] == j) & (ij[1] == k))
    if np.any(tau):
        np.testing.assert_allclose(abs(np.mean(tau * zq[:, j] * zq[:, k])), np.std(tau))
    beta = np.zeros_like(coefficient)
    beta[width + slot] = coefficient[width + slot]
    privileged = classical.measures(predict(beta)[1], mu, tau, unit)
    z0, z1, zdiff = [float(v[slot]) for v in zs]
    rows = []
    for name, (means, prob, loglike) in result.items():
        rows.append(
            dict(
                rule=name,
                **classical.measures(means, mu, tau, unit),
                mass=prob[slot],
                rank=1 + int((loglike > loglike[slot]).sum()),
                pair_mass=prob.sum(),
                z0=z0,
                z1=z1,
                z_diff=zdiff,
                z_r=zr[width + slot],
                oracle_mse=privileged["mse"],
            )
        )
    return rows


def run(root, part, parts):
    folder = root / "arm_evidence"
    folder.mkdir(exist_ok=True)
    ref = {
        r["sha"]: r["results"]["sparse_soft"]
        for f in (root / "classical").glob("scores_*.jsonl")
        for r in read(f)
    }
    for i, seed in enumerate(SEEDS):
        if i % parts != part:
            continue
        path = folder / f"seed_{seed}.jsonl"
        if path.exists():
            continue
        tmp = path.with_suffix(".tmp")
        with tmp.open("w") as f:
            for family, data in families(seed):
                key = fingerprint(data)
                records = audit(data, seed)
                if seed < 700530:
                    for k, v in ref[key].items():
                        np.testing.assert_allclose(
                            records[0][k], v, rtol=1.0e-6, atol=1.0e-9
                        )
                for row in records:
                    f.write(
                        json.dumps(
                            dict(seed=seed, law=family, sha=key, **row), allow_nan=False
                        )
                        + "\n"
                    )
                print(seed, family, flush=True)
        tmp.replace(path)


def summary(root):
    import pandas as pd

    folder = root / "arm_evidence"
    frame = pd.DataFrame(
        [row for seed in SEEDS for row in read(folder / f"seed_{seed}.jsonl")]
    )
    if (
        len(frame) != (12 + 48 * 8) * 4
        or frame.duplicated(["seed", "law", "rule"]).any()
    ):
        raise ValueError("wrong number of rows")
    rows = []
    for (old, law), f in frame.groupby([frame.seed < 700530, "law"]):
        n = 12 if old else 48
        draws = (
            np.random.default_rng(736291).multinomial(n, np.full(n, 1 / n), size=5000)
            / n
        )
        original = f[f.rule == "original"].sort_values("seed")
        match = f[f.rule == "difference"].sort_values("seed")
        for rule, g in f.groupby("rule"):
            by = g.sort_values("seed")
            if len(by) != n or by.sha.tolist() != original.sha.tolist():
                raise ValueError("incomplete pairing")
            est = np.sqrt(draws @ by.mse.to_numpy())
            lo, hi = np.quantile(
                100 * (est - np.sqrt(draws @ original.mse.to_numpy())), [0.025, 0.975]
            )
            dl, dh = np.quantile(
                100 * (est - np.sqrt(draws @ match.mse.to_numpy())), [0.025, 0.975]
            )
            signal = by["var"].mean() > 0
            rows.append(
                {
                    "panel": "initial" if old else "fresh",
                    "law": law,
                    "rule": rule,
                    "n": n,
                    "rmse": 100 * np.sqrt(by.mse.mean()),
                    "mean_rmse": 100 * np.sqrt(np.mean((by.pate - by.ate) ** 2)),
                    "bias": 100 * np.mean(by.pate - by.ate),
                    "within": 100 * np.sqrt(by.cmse.mean()),
                    "amplitude": 100 * by["cov"].mean() / np.sqrt(by["var"].mean())
                    if signal
                    else None,
                    "true_pair_mass": by.mass.mean() if signal else None,
                    "all_pair_mass": by.pair_mass.mean(),
                    "top": int((by["rank"] == 1).sum()) if signal else None,
                    "majority": int((by.mass > 0.5).sum()) if signal else None,
                    "oracle_rmse": 100 * np.sqrt(by.oracle_mse.mean())
                    if signal
                    else None,
                    "z0": by.z0.abs().mean(),
                    "z1": by.z1.abs().mean(),
                    "zdiff": by.z_diff.abs().mean(),
                    "zr": by.z_r.abs().mean(),
                    "vs_original_lower": lo,
                    "vs_original_upper": hi,
                    "vs_difference_lower": dl,
                    "vs_difference_upper": dh,
                }
            )
    write(folder / "comparison.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("part", type=int, nargs="?", default=0)
    p.add_argument("--parts", type=int, default=4)
    p.add_argument("--summary", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    if not 0 <= args.part < args.parts:
        p.error("part out of range")
    if args.summary:
        summary(args.root)
    else:
        run(args.root, args.part, args.parts)
