"""Information lost when an effect-modifying sign is missing at query time.

Uses the balanced-query design of unified_challenge.clinical_studies. The
oracle knows the rest of the mechanism. No generated feature or parameter
from this calculation enters any model or candidate-selection procedure.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from oci.tabular_pfn.unified_challenge import clinical_studies

from .analyze import read, write
from .evaluate import fingerprint
from .run import SEEDS


def sign_moments(known):
    """Moments of a balanced sign vector given its observed entries."""
    size = len(known)
    if size % 2 or not np.isin(known[np.isfinite(known)], (-1.0, 1.0)).all():
        raise ValueError("expected an even number of balanced signs")
    mean = known.astype(float).copy()
    miss = ~np.isfinite(mean)
    r = int(miss.sum())
    if abs(np.nansum(mean)) > r:
        raise ValueError("inconsistent margins")
    if r:
        mean[miss] = -np.nansum(mean) / r
    second = np.outer(mean, mean)
    if r > 1:
        second[np.ix_(miss, miss)] -= (1 - mean[miss][0] ** 2) / (r - 1)
    np.fill_diagonal(second, 1.0)
    return mean, second


def moments(observed, truth, flipped, sign):
    mean = np.ones(len(sign))
    second = np.ones((len(sign), len(sign)))
    for col in observed.T:
        a, b = sign_moments(col)
        mean *= a
        second *= b
    center = (truth + flipped) / 2
    slope = (truth - flipped) * sign / 2
    expected = center + slope * mean
    covariance = np.outer(slope, slope) * (second - np.outer(mean, mean))
    mse = np.diag(covariance).mean()
    cohort = max(covariance.mean(), 0.0)
    within = max(mse - cohort, 0.0)
    return {
        "mse": mse,
        "group_mean_mse": cohort,
        "cmse": within,
        "recoverable": expected.var(),
        "expected_true_var": expected.var() + within,
        "realized_true_var": truth.var(),
        "realized_cmse": (expected - truth).var(),
        "masked": np.isnan(observed).any(axis=1).mean(),
    }


def latent(seed, n, p, randomized):
    """Replay covariate identities and assignment. Check against observed records."""
    count = n + 128
    rng = np.random.default_rng([seed, 0xC11])
    x = rng.normal(size=(count, 8))

    def sign(generator):
        v = np.arange(count) % 2
        generator.shuffle(v[:n])
        generator.shuffle(v[n:])
        return v

    x[:, 0], x[:, 6], x[:, 7] = sign(rng), sign(rng), sign(rng)
    x[:, 4] = np.log1p(rng.poisson(np.exp(0.5 * x[:, 1])))
    x[:, 5] = np.tanh(x[:, 2] * x[:, 3])
    law = np.random.default_rng([seed, 0xC14])
    law.uniform(0.25, 0.85, 4)
    law.choice([-1, 1], 4)
    basis = x[:, [1, 4, 3]].copy()
    if law.integers(2):
        basis[:, 2] = np.maximum(0.0, basis[:, 2] - law.uniform(-0.6, 0.6))
    conf = basis @ (law.uniform(0.4, 1.3, 3) * law.choice([-1, 1], 3))
    e = expit(
        (0.0 if randomized else conf) + np.full(count, (-2.8, 0.0, 2.8)[seed % 3])
    )
    t = (rng.random(count) < e).astype(np.float32)
    extra = np.random.default_rng([seed, p, 0xC12])
    extras = extra.standard_t(5, (count, p - 8))
    for j in range(0, p - 8, 4):
        sign(extra)
    extra.random(extras.shape)
    idx = np.argsort(extra.permutation(p))
    return x, idx, t, e


def studies(root):
    for j in range(24):
        for obs in (0, 1):
            yield (
                "clinical",
                745240 + j,
                1280,
                32 if j % 4 in (0, 3) else 500,
                (-1) ** j,
                obs,
            )
    for pop in json.loads((root / "nested.json").read_text())["populations"]:
        yield "nested", pop["seed"], 5000, pop["p"], pop["sign"], 0


def records(root):
    checks = {
        r["sha"]
        for r in read(root / str(SEEDS[0]) / "base" / "evaluation.jsonl")
        if r["panel"] == "clinical" and r["split"] == "fresh" and r["law"] == "reversal"
    }
    checks.update(json.loads((root / "nested.json").read_text())["sha"])
    for panel, seed, n, p, orientation, obs in studies(root):
        x, order, t, e = latent(seed, n, p, not obs)

        def generate(seed=seed, n=n, p=p, orientation=orientation, obs=obs):
            for mult in (1, -1):
                yield {
                    r["endpoint"]: r
                    for r in clinical_studies(
                        seed,
                        n,
                        128,
                        widths=(p,),
                        sign=mult * orientation,
                        randomized=not obs,
                    )
                    if r["law"] == "reversal"
                }

        ordinary, reverse = generate()
        for ot, s in ordinary.items():
            other = reverse[ot]
            np.testing.assert_array_equal(s["X"], other["X"])
            np.testing.assert_array_equal(t, s["t"])
            np.testing.assert_allclose(s["true_y0"], other["true_y0"], atol=1e-10)
            z = s["X"][:, order[:8]]
            np.testing.assert_allclose(
                np.where(np.isfinite(z), x, 0.0), np.nan_to_num(z), rtol=2e-6
            )
            cols = [0, 6] if s["modifier_form"] == "pair" else [0]
            signs = (2 * x[n:, cols] - 1).prod(axis=1)
            visible = 2 * z[n:, cols] - 1
            truth = s["true_ite"][n:]
            events = s["event"]
            info = moments(visible, truth, other["true_ite"][n:], signs)
            for m in (1280, n) if panel == "nested" else (n,):
                records = (
                    np.concatenate([s["X"][:m], s["X"][n:]]),
                    t[:m],
                    s["y"][:m],
                    None if events is None else events[:m],
                    s["true_y0"][n:],
                    truth,
                    1.0,
                )
                sha = fingerprint(records)
                if sha not in checks:
                    raise ValueError("input does not match the scoring panel")
                overlap = 4 * e[:m] * (1 - e[:m])
                complete = np.isfinite(z[:m, cols]).all(axis=1)
                yield dict(
                    panel=panel,
                    n=m,
                    p=p,
                    seed=seed,
                    form=s["modifier_form"],
                    obs=obs,
                    ot=ot,
                    visible_balanced=overlap @ complete,
                    balanced=overlap.sum(),
                    sha=sha,
                    **info,
                )


def run(root, out):
    import pandas as pd

    out.mkdir(exist_ok=True, parents=True)
    rows = list(records(root))
    # The earlier panel has both treatment regimes. The new panel is nested.
    if len(rows) != 288 or len({r["sha"] for r in rows}) != 288:
        raise ValueError("unexpected number of matched studies")
    write(out / "mask_populations.csv", rows)
    results = []
    groups = ["panel", "n", "obs", "ot"]
    df = pd.DataFrame(rows)
    for (panel, n, obs, ot), g in df.groupby(groups):
        for form, part in [("all", g), *g.groupby("form")]:
            unit = 1.0 if ot == "continuous" else 100.0
            results.append(
                {
                    "panel": panel,
                    "n": n,
                    "obs": obs,
                    "ot": ot,
                    "form": form,
                    "populations": len(part),
                    "min_patient_mse": unit**2 * part.mse.mean(),
                    "min_within_rmse": unit * np.sqrt(part.cmse.mean()),
                    "true_sd": unit * np.sqrt(part.expected_true_var.mean()),
                    "max_gain": 100
                    * part.recoverable.mean()
                    / part.expected_true_var.mean(),
                    "missing_pct": 100 * part.masked.mean(),
                    "median_balanced": part.balanced.median(),
                    "median_visible_balanced": part.visible_balanced.median(),
                }
            )
    write(out / "mask_summary.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.root, args.out)
