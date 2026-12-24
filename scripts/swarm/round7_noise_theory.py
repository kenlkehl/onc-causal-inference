"""Standalone public tests of centered sparse effect learners, no pipeline fitting.

Reproduce with a single BLAS thread and PYTHONPATH set to the source root.
Use --public-width to include the public paired width experiment, which has
query truth but no query outcomes. Every fit uses only the training rows.
The separate synthetic panel also has independent validation rows for the
existing deployed-rule gate. Its midpoint and zero anchor are supplied by
construction to isolate this step. Use --center-sensitivity to compare two
outcome specifications with identical treatment effects and treatment
assignment but different prognostic functions. This is a component analysis.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import expit
from scipy.stats import t as student

from oci.swarm_pipeline.sparse_prior import sparse_prior_effect
from oci.swarm_pipeline.sparse_score import _strongest, sparse_effect
from oci.swarm_pipeline.unified_v3 import (
    _select_deployed_rule_oof,
    project_midpoint_preserving_arms,
)

LAWS = (
    "shared",
    "disjoint",
    "mixed",
    "weak",
    "dense",
    "product_shared",
    "product_disjoint",
    "square",
    "nonlinear",
    "null",
    "binary",
    "binary_null",
)
N, NV, NQ = 512, 640, 512
GRID = (0.0, 0.25, 0.50, 0.75, 1.0)


def sequence_risk(n, p, k, signal=0.82, v=0.18):
    """Exact RMS Bayes risk in an illustrative orthogonal Gaussian sequence model."""
    b2, t2 = signal**2 / k, 1.0 / (n * v)
    var, pi = b2 + t2, k / p
    h = b2 / var
    known = k * h * t2
    if k == p:
        return math.sqrt(known)

    def integrand(z):
        log_bf = 0.5 * math.log(t2 / var) + 0.5 * (b2 / t2) * z * z
        spike = expit(math.log((1 - pi) / pi) - log_bf)
        return z * z * spike * math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)

    unknown = known + 2 * k * h**2 * var * quad(integrand, 0, 14, epsabs=1e-12)[0]
    return math.sqrt(unknown)


def synthetic(law, draw, extra, pilot, *, marginal=False):
    """Known-centered effects and controlled nuisance errors on an independent population."""
    rng = np.random.default_rng([736129, draw])
    rows = N + NV + NQ
    x = rng.normal(size=(rows, 24))
    f = x.T
    w = rng.normal(size=x.shape[1])
    w /= np.linalg.norm(w)
    eta = 1.1 * f[0] + 0.7 * f[1] - 0.55 * f[2] + 0.5 * f[3] * f[4]
    e = 0.05 + 0.90 * expit(eta)
    b = (
        0.9 * f[0]
        - 0.55 * f[1]
        + 0.7 * f[3]
        + 0.5 * np.tanh(f[6])
        + 0.42 * f[3] * f[4]
        + 0.25 * (f[5] ** 2 - 1)
    )
    effect = {
        "shared": 0.62 * f[0] + 0.44 * f[1] - 0.29 * f[2],
        "disjoint": 0.62 * f[10] + 0.44 * f[11] - 0.29 * f[12],
        "mixed": 0.52 * f[9] - 0.45 * f[1] + 0.30 * f[5] + 0.20 * f[11],
        "weak": 0.28 * f[0] - 0.21 * f[1] + 0.20 * f[2],
        "dense": 0.82 * x @ w,
        "product_shared": 0.66 * f[0] * f[3] + 0.48 * f[1] * f[4],
        "product_disjoint": 0.66 * f[10] * f[11] + 0.48 * f[12] * f[13],
        "square": 0.50 * (f[7] ** 2 - 1) + 0.29 * (f[9] ** 2 - 1),
        "nonlinear": 0.7 * np.sign(f[1] * f[2]) + 0.35 * np.sin(1.5 * f[11]),
        "binary": 0.95 * f[9],
        "binary_null": np.zeros(rows),
        "null": np.zeros(rows),
        "aligned_null": np.zeros(rows),
    }[law]
    if law == "aligned_null":
        h = np.sign(f[0] * f[1])
        e, b = 0.50 + 0.30 * h, 0.85 * h * f[2] + 0.7 * f[4]
    binary = law.startswith("binary")
    if marginal:
        if binary:
            raise ValueError("The centering sensitivity is for continuous outcomes")
        b = b - (e - 0.5) * effect
    mu0, mu1 = b - 0.5 * effect, b + 0.5 * effect
    if binary:
        mu0, mu1 = expit(mu0), expit(mu1)
    truth = mu1 - mu0
    a = rng.binomial(1, e).astype(float)
    factual = mu0 + a * truth
    y = (
        rng.binomial(1, factual).astype(float)
        if binary
        else factual + rng.normal(size=rows)
    )
    actual_m = mu0 + e * truth
    q = np.clip(0.8 * e + 0.1 + 0.08 * rng.normal(size=rows), 0.025, 0.975)
    m = 0.78 * b + 0.32 * rng.normal(size=rows)
    if binary:
        m = expit(m)
    if pilot == "oracle":
        q, m = e, actual_m
    elif pilot == "only_e":
        q, m = e, np.zeros(rows)
    elif pilot == "only_m":
        q, m = np.full(rows, 0.5), actual_m
    elif pilot == "omitted":
        q, m = np.full(rows, 0.5), np.zeros(rows)
    elif pilot != "noisy":
        raise ValueError(pilot)
    full = np.column_stack((x, rng.normal(size=(rows, extra))))
    full = full[:, rng.permutation(full.shape[1])]
    return full, a, y, q, m, truth[-NQ:], binary


def _proxy_residuals(x, a, y, draw, sparse):
    """Simple three-fold pilot regressions, deliberately distinct from V3.5."""
    folds = np.random.default_rng([1851, draw]).permutation(len(a)) % 3
    out = np.zeros((len(a), 2))
    for j in range(3):
        fit = folds != j
        aa, yy = a[fit], y[fit]
        center, scale = x[fit].mean(axis=0), np.maximum(1e-8, x[fit].std(axis=0))
        z = np.clip((x - center) / scale, -6, 6)
        n, p = z[fit].shape
        if sparse:
            ac = aa - aa.mean()
            yc = yy - yy.mean()
            yc -= ac * ((ac @ yc) / max(1e-10, ac @ ac))
            v = np.column_stack((ac, yc))
            v /= np.maximum(1e-10, np.linalg.norm(v, axis=0))

            def score(d, v=v, n=n):
                dc = d - d.mean(axis=0)
                return (
                    n
                    * (
                        (dc.T @ v)
                        / np.maximum(1e-10, np.linalg.norm(dc, axis=0))[:, None]
                    )
                    ** 2
                )

            s = np.maximum(score(z[fit]), 0.65 * score(z[fit] ** 2)).sum(axis=1)
            keep = _strongest(s, min(24, n // 10))
            z = z[:, keep[s[keep] > 2 * np.log(p)]]
        z = np.column_stack((np.ones(len(a)), z))
        xt = z[fit]
        penalty = np.diag(
            np.r_[1e-7, np.full(xt.shape[1] - 1, 1.0 if sparse else 0.5 * p)]
        )
        coef = np.zeros(xt.shape[1])
        coef[0] = np.log(aa.mean() / (1 - aa.mean()))
        for _ in range(6):
            q = expit(xt @ coef)
            gram = xt.T @ ((q * (1 - q))[:, None] * xt) + penalty
            coef += np.linalg.solve(gram, xt.T @ (aa - q) - penalty @ coef)
        q = np.clip(expit(z[~fit] @ coef), 0.03, 0.97)
        h = np.column_stack((xt, aa - 0.5))
        hv = np.column_stack((z[~fit], q - 0.5))
        penalty = np.diag(
            np.r_[0, np.full(xt.shape[1] - 1, 2.0 if sparse else 0.8 * p), 0.1]
        )
        out[~fit, 0] = q
        out[~fit, 1] = hv @ np.linalg.solve(h.T @ h + penalty, h.T @ yy)
    return out.T


def public_width(law, draw, extra, pilot):
    from scripts.swarm.round7_development import width_draw

    study, ate, tau, _, _, _ = width_draw(law, draw, extra)
    x = study.X_manual_ctx[:N]
    a = study.A_ctx[:N].astype(float)
    y = study.Y_ctx[:N].astype(float)
    q, m = _proxy_residuals(x, a, y, draw, pilot == "sparse")
    return np.vstack((x, study.X_manual_q)), a, y, q, m, tau - ate, False


def sensitivity(law, draw, extra, pilot, *, marginal):
    """Vary the outcome conditional mean at fixed X, A, effects and Gaussian noise."""
    x, a, y, q, m, tau, _ = synthetic(law, draw, extra, "oracle", marginal=marginal)
    a, y = a[:N], y[:N]
    if pilot == "oracle":
        q, m = q[:N], m[:N]
    else:
        q, m = _proxy_residuals(x[:N], a, y, draw, pilot == "sparse")
    return np.vstack((x[:N], x[-len(tau) :])), a, y, q, m, tau, False


def gate(train, valid, query, a, y, q, m, binary):
    """A fixed-midpoint, independent gate with known zero-effect anchor."""
    val = slice(N, N + NV)
    arms = {}
    deployed = {}
    for alpha in GRID:
        if binary:
            m0, m1 = m[:N] - 0.5 * alpha * train, m[:N] + 0.5 * alpha * train
            psi = m[:N].mean()
            d = alpha * np.r_[valid, query]
            mu0, mu1, tau = project_midpoint_preserving_arms(
                m0, m1, m[N:] - 0.5 * d, m[N:] + 0.5 * d, psi, psi, is_bounded=True
            )
            arms[alpha] = mu0[:NV], mu1[:NV]
            deployed[alpha] = tau[NV:]
        else:
            arms[alpha] = m[val] - 0.5 * alpha * valid, m[val] + 0.5 * alpha * valid
            deployed[alpha] = alpha * query
    chosen, _ = _select_deployed_rule_oof(
        GRID,
        arms,
        a[val],
        y[val],
        outcome_type="binary" if binary else "continuous",
        z_margin=float(student.ppf(0.95, NV - 1)),
        require_candidate_accepted=True,
        e_oof=q[val],
        require_orthogonal_rloss=True,
        unweighted_orth_rloss=True,
        orth_rloss_z_ratio=0.5,
        arms_ok_z=1.0,
    )
    return chosen, deployed[chosen]


def evaluate(data):
    x, a, y, q, m, tau, binary = data
    precision = np.ones(N)
    if binary:
        precision /= np.clip(m[:N] * (1 - m[:N]), 0.025, 0.25)
        precision /= precision.mean()
    has_validation = len(a) > N
    args = (
        x[:N],
        x[N : -len(tau)],
        x[-len(tau) :],
        (a - q)[:N],
        (y - m)[:N],
        precision,
    )
    result = {}
    for name, fn in (("score", sparse_effect), ("prior", sparse_prior_effect)):
        kwargs = {"treatment": a[:N], "outcome": y[:N]} if name == "prior" else {}
        tr, va, fit = fn(*args, **kwargs)
        assert np.isfinite(fit).all() and abs(tr.mean()) < 1e-8
        error, sd, target = np.std(fit - tau), np.std(fit), np.std(tau)
        cov = (sd**2 + target**2 - error**2) / 2
        aligned = max(cov, 0) / max(sd, 1e-12)
        angle = max(0, target**2 - aligned**2)
        amplitude = (sd - aligned) ** 2 - 2 * min(cov, 0.0)
        assert abs(error**2 - angle - amplitude) < 1e-8
        record = {
            "centered": error,
            "pred_sd": sd,
            "true_sd": target,
            "angle_mse": angle,
            "scale_mse": amplitude,
        }
        if has_validation:
            alpha, final = gate(tr, va, fit, a, y, q, m, binary)
            record.update(
                opened=float(alpha > 0), alpha=alpha, gated=np.std(final - tau)
            )
        result[name] = record
    return result


def run_cases(draws, start, include_width, center_sensitivity=False):
    cases = [("synthetic", law, pilot) for law in LAWS for pilot in ("oracle", "noisy")]
    cases.extend(
        ("synthetic", "aligned_null", pilot)
        for pilot in ("oracle", "noisy", "only_e", "only_m", "omitted")
    )
    if include_width:
        cases.extend(
            ("width", law, pilot)
            for law in ("sparse", "product", "dense", "zero")
            for pilot in ("sparse", "ridge")
        )
    if center_sensitivity:
        cases = [
            (center, law, pilot)
            for center in ("midpoint", "marginal")
            for law in (
                "shared",
                "disjoint",
                "product_shared",
                "product_disjoint",
                "dense",
            )
            for pilot in ("oracle", "sparse", "ridge")
        ]
    for family, law, pilot in cases:
        generate = public_width if family == "width" else synthetic
        kwargs = {}
        if center_sensitivity:
            generate = sensitivity
            kwargs = {"marginal": family == "marginal"}
        for extra in (0, 200):
            records = [
                evaluate(generate(law, d, extra, pilot, **kwargs))
                for d in range(start, start + draws)
            ]
            row = {
                "family": family,
                "law": law,
                "pilot": pilot,
                "extra": extra,
                "start": start,
                "draws": draws,
            }
            for metric in records[0]["score"]:
                values = np.array(
                    [[r[k][metric] for k in ("score", "prior")] for r in records]
                )
                row["score_" + metric], row["prior_" + metric] = values.mean(axis=0)
                diff = values[:, 1] - values[:, 0]
                if metric in ("centered", "gated"):
                    row[metric + "_paired_se"] = np.std(diff, ddof=1) / math.sqrt(draws)
            yield row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--public-width", action="store_true")
    modes.add_argument("--center-sensitivity", action="store_true")
    ap.add_argument("--draws", type=int, default=64)
    ap.add_argument("--start", type=int, default=200)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.draws < 2 or args.start < 0:
        ap.error("Use at least two draws and a nonnegative start")
    for k in (3, 5, 8, 24):
        clean, wide = (sequence_risk(N, p, k) for p in (24, 224))
        print(
            f"Normal sequence k={k}  clean={clean:.4f}  wide={wide:.4f}  ratio={wide / clean:.4f}"
        )
    with args.out.open("x", newline="") as stream:
        for idx, row in enumerate(
            run_cases(
                args.draws, args.start, args.public_width, args.center_sensitivity
            )
        ):
            if idx == 0:
                writer = csv.DictWriter(stream, list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(
                row["family"],
                row["law"],
                row["pilot"],
                row["extra"],
                f"{row['score_centered']:.4f} {row['prior_centered']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
