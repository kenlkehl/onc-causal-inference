"""Development-only ablations of the sparse expert on public synthetic draws.

Run in one process. Small local patches change one internal choice for each
fit and revert immediately. They do not modify any project or model files.
No pipeline fits, held-out studies or deployment decisions are made here.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from unittest.mock import patch

import numpy as np

from oci.swarm_pipeline import sparse_prior, sparse_score
from scripts.swarm.round7_noise_theory import (
    NQ,
    NV,
    N,
    gate,
    public_width,
    sensitivity,
    synthetic,
)

SIGNALS = ("shared", "disjoint", "product_shared", "product_disjoint", "dense")
NULLS = ("null", "aligned_null")


def uniform_prior(main, i, j, masses, side, strength):
    return masses


def ablate(data):
    x, a, y, q, m, tau, _ = data
    w, r = a - q, y - m
    rows = x[:N], x[:0], x[-len(tau) :]
    weight = np.ones(N)

    def score():
        return sparse_score.sparse_effect(*rows, w, r, weight)[2]

    def prior(W=w, R=r, Y=y):
        return sparse_prior.sparse_prior_effect(
            *rows, W, R, weight, treatment=a, outcome=Y
        )[2]

    # One path from the original sparse score to the proposed candidate.
    predictions = {"score": score()}
    with patch.object(sparse_score, "_fit_effects", sparse_prior._fit_adaptive):
        predictions["updated"] = score()
    # The revised prior uses the cross-fitted residual directly. Its
    # previous "shared" and "adjusted" variants are now the same as "prior"
    # and "uniform". Use the archived source to replay the original runs.
    predictions["prior"] = prior()

    # Checks for path dependence and a simpler model with no supplied pilots.
    with patch.object(sparse_prior, "_prior", uniform_prior):
        predictions["uniform"] = prior()
    with patch.object(sparse_prior, "_fit_adaptive", sparse_score._fit_effects):
        predictions["fixed"] = prior()
    # This diagnostic changes the supplied propensity, including the
    # prognostic control, and never changes the estimator internally.
    predictions["half_pilot"] = prior(0.5 * w + 0.5 * (a - a.mean()))
    predictions["raw"] = prior(a - a.mean(), y - y.mean())
    result = {key: float(np.std(pred - tau)) for key, pred in predictions.items()}

    # A separate diagnostic under a treatment-specific shift in outcome.
    # Re-estimating an entire pipeline can change the supplied pilots.
    def remove_constant(R, Y):
        psi = (R @ w) / (w @ w)
        return prior(R=R - psi * w, Y=Y - psi * a)

    centered = remove_constant(r, y)
    shift = prior(R=r + 2 * w, Y=y + 2 * a)
    shift_centered = remove_constant(r + 2 * w, y + 2 * a)
    result.update(
        centered=float(np.std(centered - tau)),
        offset_sd=float(np.std(shift - predictions["prior"])),
        centered_offset_sd=float(np.std(shift_centered - centered)),
    )
    return result


def component_cases(start, draws):
    cases = [
        (center, law, "ridge") for center in ("midpoint", "marginal") for law in SIGNALS
    ]
    cases.extend(("midpoint", law, "ridge") for law in NULLS)
    cases.extend(("midpoint", law, "oracle") for law in SIGNALS + NULLS)
    for center, law, pilot in cases:
        rows = [
            ablate(sensitivity(law, d, 200, pilot, marginal=center == "marginal"))
            for d in range(start, start + draws)
        ]
        record = {
            "center": center,
            "law": law,
            "pilot": pilot,
            "extra": 200,
            "start": start,
            "draws": draws,
        }
        reference = np.array([r["prior"] for r in rows])
        for k in rows[0]:
            values = np.array([r[k] for r in rows])
            assert np.isfinite(values).all()
            record[k] = values.mean()
            if k != "prior" and "offset" not in k:
                record[k + "_paired_se"] = np.std(values - reference, ddof=1) / np.sqrt(
                    draws
                )
        yield record


def correction(x, a, y, q):
    """Exploratory one-split calibration of residual treatment, discarded."""
    z = np.clip((x - x.mean(axis=0)) / np.maximum(x.std(axis=0), 1e-8), -6.0, 6.0)
    c, _, _ = sparse_prior._auxiliary_support(z, a, y)
    if not c.shape[1]:
        return q, 0
    n, p = z.shape
    cuts = np.quantile(c, np.linspace(0.10, 0.90, 9), axis=0)
    in_low = (c[:, :, None] < cuts.T[None, :, :]).reshape(n, -1)
    z = in_low - in_low.mean(axis=0)
    r = a - q
    w = r - r.mean()
    num = w @ z
    den = np.maximum((z * z).sum(axis=0), 1e-9)
    stat = (num**2 / den) / max(1e-9, (w @ w) / n)
    threshold = 2.0 * np.log(9 * p * (p + 1))
    best = np.flatnonzero(stat >= stat.max() - 1e-9)
    if stat[best[0]] < threshold:
        return q, 0
    bump = (z[:, best] @ (num[best] / den[best])) / len(best)
    return np.clip(q + 0.95 * bump, 0.02, 0.98), 1


def omitted(draw, law):
    """Confounded nulls with both nuisance signals omitted."""
    rng = np.random.default_rng([398826, draw])
    nrows = N + NV + NQ
    x = rng.normal(size=(nrows, 224))
    f = x.T
    g = {
        "sign2": np.sign(f[0] * f[1]),
        "sign3": np.sign(f[0] * f[1] * f[3]),
        "mix": np.tanh(f[0] + 0.8 * f[1]),
        "prox": np.tanh(2 * f[0] * f[1]),
        "clip": np.clip(f[0] / 1.8, -1, 1),
        "smooth": np.sin(2 * f[0]),
    }[law]
    e = 0.5 + 0.36 * g
    b = 1.1 * g * f[2] + 0.7 * f[4]
    a = rng.binomial(1, e).astype(float)
    y = b + rng.normal(size=nrows)
    q = np.full(nrows, 0.5)
    m = np.zeros(nrows)
    x = x[:, rng.permutation(x.shape[1])]
    return x, a, y, q, m, np.zeros(NQ), False


def correction_cases(start, draws):
    cases = [
        ("omitted", law) for law in ("sign2", "sign3", "mix", "prox", "clip", "smooth")
    ]
    cases.extend(
        ("noisy", law) for law in ("shared", "dense", "mixed", "product_shared", "null")
    )
    cases.extend(("ridge", law) for law in ("sparse", "product", "zero"))
    for pilot, law in cases:
        values = []
        for draw in range(start, start + draws):
            if pilot == "ridge":
                data = public_width(law, draw, 200, pilot)
            elif pilot == "noisy":
                data = synthetic(law, draw, 200, pilot)
            else:
                data = omitted(draw, law)
            x, a, y, q, m, t, _ = data
            alt, flag = correction(x[:N], a[:N], y[:N], q[:N])
            metrics = [flag]
            for raw in (q[:N], alt):
                tr, va, qu = sparse_prior.sparse_prior_effect(
                    x[:N],
                    x[N : -len(t)],
                    x[-len(t) :],
                    a[:N] - raw,
                    (y - m)[:N],
                    np.ones(N),
                    treatment=a[:N],
                    outcome=y[:N],
                )
                metrics.append(np.std(qu - t))
                if len(a) > N:
                    alpha, pred = gate(tr, va, qu, a, y, q, m, False)
                    metrics += [np.std(pred - t), float(alpha > 0)]
                else:
                    metrics += [0.0, 0.0]
            values.append(metrics)
        means = np.mean(values, axis=0)
        assert np.isfinite(means).all()
        yield {
            "pilot": pilot,
            "law": law,
            "extra": 200,
            "start": start,
            "draws": draws,
            "changed": means[0],
            "prior": means[1],
            "corrected": means[4],
            "gated": means[2] if pilot != "ridge" else None,
            "gated_corrected": means[5] if pilot != "ridge" else None,
            "opened": means[3] if pilot != "ridge" else None,
            "opened_corrected": means[6] if pilot != "ridge" else None,
        }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--correction", action="store_true")
    ap.add_argument("--draws", type=int, default=32)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.draws < 2 or args.start < 0:
        ap.error("Use at least two draws and a nonnegative start")
    run = correction_cases if args.correction else component_cases
    with args.out.open("x", newline="") as stream:
        for idx, row in enumerate(run(args.start, args.draws)):
            if idx == 0:
                writer = csv.DictWriter(stream, list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(
                row.get("center", ""),
                row["law"],
                row["pilot"],
                f"{row['prior']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
