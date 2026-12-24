#!/usr/bin/env python3
"""Synthetic component check of an additional sparse nuisance model.

Run from the source root with PYTHONPATH=$PWD, one BLAS thread and a fresh
output path. The training routines accept factual inputs only. No complete
pipeline or evaluation suite is loaded. See tabular.md for scope and caveats.
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import expit

from docs.swarm.round7.tabular_models import sparse_nuisance
from oci.swarm_pipeline import unified_v3 as uv
from oci.swarm_pipeline.sparse_prior import sparse_prior_effect
from oci.swarm_pipeline.sparse_propensity import sparse_propensity
from oci.swarm_pipeline.sparse_score import _strongest
from scripts.swarm.round7_noise_theory import NQ, NV, N, gate, synthetic

CASES = (
    "additive_null",
    "random_null",
    "smooth_null",
    "off_center_null",
    "sparse",
    "dense",
    "noisy",
    "dense_assignment",
    "binary_null",
    "binary_effect",
    "three_way_null",
    "omitted_null",
    "public_aligned",
)
OPTIONS = {
    "base": (False, False),
    "q": (True, False),
    "m": (False, True),
    "both": (True, True),
}


@dataclass
class Sample:
    x: np.ndarray
    a: np.ndarray
    y: np.ndarray
    binary: bool
    e: np.ndarray
    mu0: np.ndarray
    mu1: np.ndarray


def sample(case, draw, extra):
    """Pair narrow and wide observations using a separate distractor stream."""
    if case == "public_aligned":
        x, a, y, e, m, _, binary = synthetic("aligned_null", draw, extra, "oracle")
        return Sample(x, a, y, binary, e, m, m)
    seed = [91007, CASES.index(case), draw]
    rng = np.random.default_rng(seed)
    extra_rng = np.random.default_rng([*seed, 1])
    n = N + NV + NQ
    x = rng.standard_normal((n, 24))
    z = x.T
    # The latent baseline is used only in the omitted-variable stress case.
    hidden = rng.choice([-1.0, 1.0], n)
    eta = 1.45 * z[0] - 0.94 * z[1] + 0.68 * z[2]
    b = 0.9 * z[0] + 0.46 * z[2] - 0.8 * z[3] + 0.45 * (z[6] ** 2 - 1.0)
    e = 0.09 + 0.82 * expit(eta)
    t = np.zeros(n)
    noise = 1.0
    if case == "random_null":
        e = np.full(n, 0.5)
        b = np.zeros(n)
        noise = 3.0
    elif case in {"smooth_null", "off_center_null", "three_way_null", "omitted_null"}:
        if case == "smooth_null":
            h = np.tanh(1.8 * z[0]) * np.tanh(1.8 * z[1])
        elif case == "off_center_null":
            h = np.sign(z[0] - 0.45) * np.sign(z[1] + 0.28)
        elif case == "three_way_null":
            x[:, :3] = rng.choice([-1.0, 1.0], (n, 3))
            h = x[:, :3].prod(axis=1)
        else:
            h = hidden
        e = 0.48 + 0.32 * h
        b = h * (0.65 + 1.3 * z[3]) - 0.45 * z[5]
    elif case in {"sparse", "noisy", "dense"}:
        e = 0.09 + 0.82 * expit(eta + 1.35 * z[3] * z[4])
        b += 0.7 * z[3] * z[4]
        if case == "dense":
            w = rng.standard_normal(x.shape[1])
            t = 0.95 * x @ w / np.linalg.norm(w)
        else:
            t = 0.72 * z[0] - 0.48 * z[10] + 0.37 * z[11] * z[12]
        if case == "noisy":
            noise = 3.0
    elif case == "dense_assignment":
        # Correlation and numerous weak assignment and prognosis coefficients.
        for j in range(1, x.shape[1]):
            x[:, j] = 0.6 * x[:, j - 1] + 0.8 * x[:, j]
        w = rng.standard_normal(x.shape[1])
        h = x @ w / np.linalg.norm(w)
        e = 0.1 + 0.8 * expit(1.7 * h)
        b = h + 0.4 * z[2] - 0.5 * z[7]
        t = 0.8 * z[15] + 0.45 * z[17]
    elif case in {"binary_null", "binary_effect"}:
        h = np.tanh(1.7 * z[0] * z[1])
        e = 0.5 + 0.33 * h
        b = 0.85 * z[3] + 1.15 * h * (0.75 + z[2])
        if case == "binary_effect":
            # Independent symmetric modifier gives population risk difference zero.
            t = 1.4 * z[11]
    elif case != "additive_null":
        raise ValueError(case)
    binary = case.startswith("binary")
    mu0, mu1 = b - t / 2, b + t / 2
    if binary:
        mu0, mu1 = expit(mu0), expit(mu1)
    a = rng.binomial(1, e).astype(float)
    factual = np.where(a > 0, mu1, mu0)
    y = (
        rng.binomial(1, factual).astype(float)
        if binary
        else factual + noise * rng.standard_normal(n)
    )
    if case == "omitted_null":
        # Observed-data propensity and causal arm means given the measured X.
        e = np.full(n, 0.48)
        mu0 = mu1 = -0.45 * z[5]
    x = np.column_stack((x, extra_rng.normal(size=(n, extra))))
    return Sample(x[:, extra_rng.permutation(x.shape[1])], a, y, binary, e, mu0, mu1)


def _bundle(x):
    return uv._BlockBundle(
        {"manual": x}, {"manual": [str(i) for i in range(x.shape[1])]}, ("manual",)
    )


def _spline(x, v, y, binary, aux=None):
    """Use the existing V3.5 pair spline and its marginal screen."""
    rel = uv._interaction_augmented_scores(
        x, uv._marginal_relevance_scores(x, y), y - y.mean(), include_3way=False
    )
    if x.shape[1] > 64:
        cols = uv._modality_balanced_screen_cols(
            _bundle(x), x, rel, aux_scores=aux, mult=1.7, min_k=4, max_k=32
        )
        x, v, rel = x[:, cols], v[:, cols], rel[cols]
    return uv._fit_pair_spline_model(
        x, v, None, y, None, is_binary=binary, rel_scores=rel, include_3way=False
    )[1]


def _fit_library(x, v, a, y, binary, *, plain):
    """All fit arguments other than evaluation X come from one training complement."""
    if plain:
        q = sparse_propensity(x, v, a)
        m0 = m1 = None
    else:
        q, m0, m1 = sparse_nuisance(x, v, a, y, binary=binary)
    scale = np.maximum(x.std(axis=0), 1e-8)
    center = x.mean(axis=0)
    x, v = (np.clip((d - center) / scale, -6, 6) for d in (x, v))
    arm = a > 0.5
    yc = y - np.where(arm, y[arm].mean(), y[~arm].mean())
    aux = uv._marginal_relevance_scores(x, yc)
    q_spline = _spline(x, v, a, True, aux)
    q_block = uv._fit_joint_block_logistic(_bundle(x), _bundle(v), None, a, None)[0]
    # Pooled screened regression in the spirit of the public pilot, with
    # symmetric signed arm coding and the same variables in the two models.
    joint = uv._marginal_relevance_scores(x, a) + aux
    keep = _strongest(joint, min(24, len(x) // 10))
    keep = keep[joint[keep] > 2 * np.log(x.shape[1])]
    xt, xv = x[:, keep], v[:, keep]
    b, coef = uv._fit_l2_logistic_exact(xt, a, lam=1.0)
    q_screen = expit(b + xv @ coef)
    design = np.column_stack((2 * a - 1, xt))
    if binary:
        b, coef = uv._fit_l2_logistic_exact(design, y, lam=1.0)
    else:
        d = np.column_stack((np.ones(len(xt)), design))
        penalty = np.diag(np.r_[0.0, 0.1, np.full(len(keep), 2.0)])
        b, *coef = np.linalg.solve(d.T @ d + penalty, d.T @ y)
    midpoint = b + xv @ coef[1:]
    out = []
    for mask, sign, pred in ((~arm, -1, m0), (arm, 1, m1)):
        m_screen = midpoint + sign * coef[0]
        if binary:
            m_screen = expit(m_screen)
        m_spline = _spline(x[mask], v, y[mask], binary)
        adjusted = (m_screen, m_spline) if plain else (m_screen, m_spline, pred)
        out.append(np.column_stack(adjusted))
    return (np.column_stack((q_screen, q_spline, q_block, q)), *out)


def _stack(oof, refit, a, y, binary, opt, *, plain):
    """Fit each simplex on independent factual predictions, then predict unseen rows."""
    q_on, m_on = OPTIONS[opt]
    vals, weights = [], []
    for idx, (fit, eva) in enumerate(zip(oof, refit, strict=True)):
        include = q_on if idx == 0 else m_on
        if not include and (idx == 0 or not plain):
            fit, eva = fit[:, :-1], eva[:, :-1]
        is_bin = binary or idx == 0
        if idx == 0:
            target, mask = a, np.ones(len(a), dtype=bool)
        else:
            target, mask = y, a == idx - 1
        scale = 1.0 if is_bin else max(y.std(), 1e-6)
        w = uv._fit_simplex_weights(
            fit[mask] / scale, target[mask] / scale, is_binary=is_bin
        )
        val = eva @ w
        if idx == 0:
            val = np.clip(val, 0.015, 0.985)
        vals.append(val)
        weights.append(w[-1] if include else 0.0)
    return np.column_stack(vals), np.array(weights)


def _collect(rows, predictions):
    out = [np.full((len(rows), p.shape[1]), np.nan) for p in predictions[0][1]]
    for ix, matrices in predictions:
        pos = np.searchsorted(rows, ix)
        for m, vals in zip(out, matrices, strict=True):
            m[pos] = vals
    assert all(np.isfinite(m).all() for m in out)
    return out


def nuisance(x, v, a, y, binary, fold, *, plain=False):
    """Nested three-fold cross-fitting with independent training complements."""
    methods = ("base", "q") if plain else OPTIONS
    rows = np.arange(len(a))
    final = {opt: np.full((len(a) + len(v), 3), np.nan) for opt in methods}
    weights = {}
    # A one-fold library predicts each of the other folds for the nested weights.
    single = {}
    for k in range(3):
        fit = rows[fold == k]
        hold = rows[fold != k]
        single[k] = (
            hold,
            _fit_library(x[fit], x[hold], a[fit], y[fit], binary, plain=plain),
        )
    all_inner = []
    for j in range(3):
        fit = rows[fold != j]
        hold = rows[fold == j]
        library = _fit_library(x[fit], x[hold], a[fit], y[fit], binary, plain=plain)
        all_inner.append((hold, library))
        inner = []
        for k in range(3):
            if k == j:
                continue
            ids, preds = single[k]
            valid = fold[ids] != j
            inner.append((ids[valid], [pred[valid] for pred in preds]))
        paired = _collect(fit, inner)
        for opt in methods:
            final[opt][hold] = _stack(
                paired, library, a[fit], y[fit], binary, opt, plain=plain
            )[0]
    library = _fit_library(x, v, a, y, binary, plain=plain)
    pooled = _collect(rows, all_inner)
    for opt in methods:
        final[opt][len(a) :], weights[opt] = _stack(
            pooled, library, a, y, binary, opt, plain=plain
        )
    return final, weights


def run(d, draw, *, plain=False):
    fold = np.random.default_rng([39581, draw]).permutation(N) % 3
    estimates, weights = nuisance(
        d.x[:N], d.x[N:], d.a[:N], d.y[:N], d.binary, fold, plain=plain
    )
    val = slice(N, N + NV)
    truth = d.mu1[-NQ:] - d.mu0[-NQ:]
    a, y = d.a[:N], d.y[:N]
    av, yv = d.a[val], d.y[val]
    results = {}
    for opt, pred in estimates.items():
        q, m0, m1 = pred.T
        m = (1 - q) * m0 + q * m1
        prec = np.ones(N)
        if d.binary:
            prec /= np.clip(m[:N] * (1 - m[:N]), 0.025, 0.25)
            prec /= prec.mean()
        tr, va, query = sparse_prior_effect(
            d.x[:N],
            d.x[val],
            d.x[-NQ:],
            a - q[:N],
            y - m[:N],
            prec,
            treatment=a,
            outcome=y,
        )
        # Hold the fitted arm midpoint fixed and use the public zero-anchor
        # component diagnostic. This never passes query outcomes to the gate.
        alpha, effect = gate(
            tr, va, query, d.a[: N + NV], d.y[: N + NV], q, (m0 + m1) / 2, d.binary
        )
        qv, v0, v1 = q[val], m0[val], m1[val]
        aipw = np.mean(v1 - v0 + av * (yv - v1) / qv - (1 - av) * (yv - v0) / (1 - qv))
        e = d.e[val]
        mtrue = (1 - e) * d.mu0[val] + e * d.mu1[val]
        bias = (e - qv) * (mtrue - m[val]) / (e * (1 - e) + (e - qv) ** 2)
        results[opt] = {
            "qrmse": np.mean((qv - e) ** 2) ** 0.5,
            "mrmse": np.mean((m[val] - mtrue) ** 2) ** 0.5,
            "bias_sd": bias.std(),
            "m0rmse": np.mean((v0 - d.mu0[val]) ** 2) ** 0.5,
            "m1rmse": np.mean((v1 - d.mu1[val]) ** 2) ** 0.5,
            "clipped": np.mean((qv == 0.015) | (qv == 0.985)),
            "aipw": aipw,
            "abs_aipw": abs(aipw),
            "wq": weights[opt][0],
            "wm": weights[opt][1:].mean(),
            "true_sd": truth.std(),
            "raw": (query - truth).std(),
            "alpha": alpha,
            "opened": int(alpha > 0),
            "gated": (effect - truth).std(),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--extra", nargs="+", type=int, default=[0, 200])
    parser.add_argument(
        "--plain",
        action="store_true",
        help="Test the final propensity candidate without splits or outcome changes",
    )
    parser.add_argument("--draws", type=int, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    with args.out.open("x", newline="") as f:
        writer = None
        for case in args.cases:
            for extra in args.extra:
                runs = []
                for draw in range(args.start, args.start + args.draws):
                    res = run(sample(case, draw, extra), draw, plain=args.plain)
                    runs.append(res)
                    for opt, stats in res.items():
                        row = dict(
                            case=case, extra=extra, draw=draw, method=opt, **stats
                        )
                        if writer is None:
                            writer = csv.DictWriter(f, list(row), lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(row)
                    f.flush()
                print(case, extra, "seconds", round(time.perf_counter() - start, 1))
                for key in ("qrmse", "mrmse", "opened", "gated", "abs_aipw"):
                    print(
                        key,
                        *(f"{np.mean([r[o][key] for r in runs]):.3f}" for o in runs[0]),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
