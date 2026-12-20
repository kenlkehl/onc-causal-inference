"""Audit two frozen rankings by rerandomizing independent validation patients.

This study reuses the external patients with their exact simulation means. The
audit only receives predetermined predictions, allocation odds and one
randomly assigned outcome per patient. Only benchmark calculations see truth.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from oci.trajectory_learning.observations import Records

from . import crossover_summary as stored
from . import (
    crossover_trial,
    path_study,
    rank_trial,
    reader_eval,
    transport_mixed,
    transport_records,
)
from .extra_panel import checksum

DRAWS = 256
SCORE = (
    "rank",
    "fifth_contrast",
    "fifth_allocation",
    "half_contrast",
    "half_allocation",
)
LEVELS = ("text", "combined")


def conditional(means, ot, unit, rng, count):
    """Known first two moments and one sampled outcome per assigned arm."""
    n = len(means)
    a = rng.integers(0, 2, size=(count, n))
    selected = means[np.arange(n), a]
    if ot == "binary":
        y = (rng.random(a.shape) < selected).astype(float)
        var = means * (1.0 - means)
    elif ot == "continuous":
        y = selected + unit * rng.standard_normal(a.shape)
        var = np.full_like(means, float(unit) ** 2)
    elif ot == "rmst":
        # Mixture of a restricted time before the horizon and survival past it.
        k = 5.0
        survive = 0.40 * means / unit
        short = (means / unit - survive) / (1 - survive)
        second = survive + (1 - survive) * (short**2 + short * (1 - short) / (k + 1))
        var = unit**2 * second - means**2
        idx = np.arange(n), a
        t = short[idx]
        y = unit * np.where(
            rng.random(a.shape) < survive[idx], 1.0, rng.beta(k * t, k * (1 - t))
        )
    else:
        raise ValueError("invalid endpoint")
    return a, y, var


def exact(weights, anchor, truth, var):
    """Exact mean and SD conditional on cohort membership and frozen scores."""
    delta = truth - anchor
    second = 2 * (var + delta**2).sum(1)
    expected = delta[:, 1] - delta[:, 0]
    variance = second - expected**2
    if np.min(variance) < -1.0e-8:
        raise ArithmeticError("negative variance")
    n = len(anchor)
    return float(weights @ (truth[:, 1] - truth[:, 0]) / n), float(
        np.sqrt(np.maximum(variance, 0) @ (weights**2)) / n
    )


def simulated(candidate, reference, truth, unit, ot, data):
    """Evaluate 256 randomizations and compute full simultaneous bands for the first."""
    a, y, var = data
    n = len(candidate)
    forecasts = {"candidate": candidate, "reference": reference}
    w, _ = rank_trial.comparison(forecasts, "higher", None)
    b = (candidate + reference) * 0.5
    # Supply the actual restricted time as fully observed at this horizon.
    q = rank_trial.evaluate(
        candidate,
        a[0],
        y[0],
        np.full(n, 0.5),
        endpoint=ot,
        direction="higher",
        event=(y[0] < unit).astype(int) if ot == "rmst" else None,
        horizon=float(unit) if ot == "rmst" else None,
        reference=reference,
    )
    ratio = (1.0 if ot == "continuous" else 100.0) / unit
    diff = b[:, 1] - b[:, 0]
    residual = (4.0 * a - 2) * (y - b[np.arange(n), a])
    for model, rows in w.items():
        for k in SCORE:
            weight = rows[k]
            mean, sd = exact(weight, b, truth, var)
            estimates = (residual @ weight + weight @ diff) / n
            check = q[model][k]
            np.testing.assert_allclose(
                check["estimate"], estimates[0], atol=1.0e-9, rtol=1.0e-7
            )
            ci = check["simultaneous95"]
            informative = sd * ratio > 1.0e-8
            meaningful = abs(mean) * ratio > 1.0e-8
            yield {
                "model": model,
                "quantity": k,
                "n": n,
                "truth": mean * ratio,
                "first": float(estimates[0] * ratio),
                "se": sd * ratio,
                "standardized": abs(mean) / sd if informative else None,
                "positive": float(mean > 0.0) if meaningful else None,
                "observed_positive": float((estimates > 0.0).mean())
                if meaningful
                else None,
                "same_sign": float((estimates * mean > 0.0).mean())
                if meaningful
                else None,
                "mc_sd_ratio": float(estimates.std(ddof=1) / sd)
                if informative
                else None,
                "z2": float(np.mean((estimates * np.sign(mean)) > 1.96 * sd))
                if meaningful
                else None,
                "band_half": 0.5 * (ci[1] - ci[0]) * ratio if ci is not None else None,
                "covered": float(ci[0] - 1.0e-10 <= mean <= ci[1] + 1.0e-10)
                if ci is not None
                else None,
                "clear": float(ci[0] > 1.0e-10 or ci[1] < -1.0e-10)
                if ci is not None
                else None,
            }


def scores(a, groups):
    matrix = np.load(a.root / "train" / "documented.fp64.npy", mmap_mode="r")
    for i, s in enumerate(groups):
        records = Records.load(a.home / "data" / str(i) / "numeric.npz", s.rows)
        series = path_study.Paths.collect(records, s.n)
        count = 0
        for j, design in enumerate(crossover_trial.design()):
            kind, r, law = design
            for code, (ot, policy, obs) in enumerate(
                crossover_trial.generate(*design, i, matrix[s.rows, :70], series)
            ):
                file = transport_mixed.destination(a.out, i, design, ot, policy)
                rec = json.loads(file.read_text())
                info = {
                    "index": i,
                    "lock": a.frozen,
                    "setting": kind,
                    "repeat": r,
                    "law": law,
                    "ot": ot,
                    "policy": policy,
                    "sample": reader_eval.study_id(obs),
                }
                stored.validate(rec, info, file=file)
                if not rec["supported"]:
                    continue
                t = obs.target[s.internal :]
                # Preserve identical randomized experiments for the two context policies.
                rng = np.random.default_rng([7466582, i, j, code // 2])
                draws = conditional(t, ot, obs.unit, rng, DRAWS)
                count += 1
                with np.load(file.with_suffix(".npz"), allow_pickle=False) as pred:
                    for level in LEVELS:
                        base = pred[level + "_base"][s.internal :]
                        blend = pred[level + "_half"][s.internal :]
                        for row in simulated(blend, base, t, obs.unit, ot, draws):
                            yield {
                                "site": i,
                                "repeat": r,
                                "setting": kind,
                                "law": law,
                                "ot": ot,
                                "policy": policy,
                                "configuration": level,
                                "variable": float(
                                    np.diff(t, axis=1).std() / obs.unit > 1.0e-7
                                ),
                                **row,
                            }
        print(i, count, "supported", flush=True)


def run(a):
    import pandas as pd

    groups = transport_records.populations(a.root)
    locked = json.loads((a.out / "forecast_protocol.json").read_text())
    if checksum(locked) != a.frozen:
        raise ValueError("incorrect forecast archive")
    df = pd.DataFrame(scores(a, groups))
    keys = ["ot", "configuration", "model", "quantity"]
    out = a.out / "rank_trial"
    out.mkdir(exist_ok=True, parents=True)
    coverage = (
        df[df.ot != "continuous"]
        .groupby(
            ["site", "repeat", "setting", "law", "ot", "policy", "configuration"],
            dropna=False,
        )
        .covered.min()
    )
    # Repeated table laws have two draws. Include each draw separately.
    for name, fields in (
        ("overall", []),
        ("setting", ["setting"]),
        ("variation", ["variable"]),
        ("policy", ["policy"]),
        ("law", ["setting", "law"]),
    ):
        result = df.groupby([*keys, *fields], dropna=False).agg(
            cases=("n", "size"),
            nonzero=("same_sign", "count"),
            truth=("truth", "mean"),
            observed=("first", "mean"),
            positive=("positive", "mean"),
            observed_positive=("observed_positive", "mean"),
            se=("se", "median"),
            detectable=("z2", "mean"),
            mc_sd=("mc_sd_ratio", "median"),
            ratio=("standardized", "median"),
            correct=("same_sign", "mean"),
            band_half=("band_half", "median"),
            covered=("covered", "mean"),
            clear=("clear", "mean"),
        )
        result.to_csv(out / (name + ".csv"))
    coverage.groupby(["ot", "configuration"]).agg(["mean", "size"]).to_csv(
        out / "coverage.csv"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--frozen", required=True)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--home", type=Path, default=Path("lab/transport"))
    p.add_argument("--models", type=Path, default=Path("research_models"))
    run(p.parse_args())
