"""Sensitivity of *external* performance checks to hidden treatment selection.

The reference probabilities must be supplied, independently fixed values.
The odds assumption concerns the actual decision given potential outcomes,
not just the probability conditional on observed covariates. Incomplete
follow-up supplies bounds on the factual response. No imputed outcomes.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from .trial_check import index


def divide(lo, hi, p, q):
    """Extrema of [lo, hi] divided by a probability in [p, q]."""
    return np.minimum(lo / p, lo / q), np.maximum(hi / p, hi / q)


def intervals(pred, treatment, lower, upper, probability, odds, bounds):
    """Residual envelopes and a range for each independent random variable.

    The first two entries of each tuple are observed. The range used
    for concentration cannot use assignment or outcome observations.
    """
    low, high = bounds
    a = np.asarray(treatment, dtype=bool)
    # Compute complementary probabilities directly, avoiding cancellation.
    p = np.asarray(probability, dtype=float)
    r = 1.0 - p
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        lo1 = p / (p + odds * r)
        hi1 = odds * p / (odds * p + r)
        lo0 = r / (r + odds * p)
        hi0 = odds * r / (odds * r + p)
    if (
        not all(np.isfinite(u).all() and (u > 0.0).all() for u in [lo0, hi0, lo1, hi1])
        or min(lo0.min(), lo1.min()) < 1.0e-12
    ):
        raise ValueError("extreme weights, use a different study or population")
    zero = divide(lower - pred[:, 0], upper - pred[:, 0], lo0, hi0)
    one = divide(lower - pred[:, 1], upper - pred[:, 1], lo1, hi1)
    c, d = pred.T
    yield (np.where(a, 0.0, zero[0]), np.where(a, 0.0, zero[1]), (high - low) / lo0)
    yield (np.where(a, one[0], 0.0), np.where(a, one[1], 0.0), (high - low) / lo1)
    left = np.minimum((low - d) / lo1, (c - high) / lo0)
    right = np.maximum((high - d) / lo1, (c - low) / lo0)
    yield (np.where(a, one[0], -zero[1]), np.where(a, one[1], -zero[0]), right - left)


def enclose(base, factor, residual, alpha):
    """Average of base + factor * residual with a pointwise confidence set."""
    lo, hi, span = residual
    a, b = factor * lo, factor * hi
    low = float(np.mean(base + np.minimum(a, b)))
    high = float(np.mean(base + np.maximum(a, b)))
    radius = float(
        np.linalg.norm(factor * span) * np.sqrt((np.log(2.0) - np.log(alpha)) * 0.5) / len(lo)
    )
    if not np.isfinite([low, high, radius]).all():
        raise ArithmeticError("nonfinite sensitivity bound")
    return {"score_range": [low, high], "interval": [low - radius, high + radius]}


def quantity(pred, residual, alternative, bins, alpha):
    centered = pred - pred.mean()
    v = float(np.mean(centered**2))
    result = {
        "predicted_mean": float(np.mean(pred)),
        "observed_mean": enclose(pred, 1.0, residual, alpha),
        "error": enclose(0.0, -1.0, residual, alpha),
        "slope": None if v <= 1.0e-14 else enclose(1.0, centered / v, residual, alpha),
        "groups": [],
    }
    for key, w in [
        ("gain_over_constant", centered),
        ("gain_over_reference", None if alternative is None else pred - alternative),
    ]:
        if w is not None:
            result[key] = enclose(w**2, 2 * w, residual, alpha)
    breaks = np.unique(np.quantile(pred, np.arange(1, bins) / bins)) if bins > 1 else []
    idx = np.searchsorted(breaks, pred)
    for j in np.unique(idx):
        keep = idx == j
        part = tuple(r[keep] for r in residual)
        result["groups"].append(
            {
                "n": int(keep.sum()),
                "predicted": float(np.mean(pred[keep])),
                "observed": enclose(pred[keep], 1.0, part, alpha),
                "error": enclose(0.0, -1.0, part, alpha),
            }
        )
    return result


def stress(
    pred,
    treatment,
    y,
    probability,
    *,
    endpoint,
    odds,
    horizon=None,
    event=None,
    bounds=None,
    reference=None,
    bins=5,
    alpha=0.05,
):
    """Evaluate one assumed bound. Do not fit or select predictions on these patients."""
    pred = np.asarray(pred, dtype=float)
    a = np.asarray(treatment)
    p = np.asarray(probability, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(pred)
    if pred.shape != (n, 2) or a.shape != (n,) or p.shape != (n,) or y.shape != (n,) or n < 2:
        raise ValueError("need one aligned observation and two predictions per person")
    if not np.isin(a, [0, 1]).all() or not ((p > 0) & (p < 1)).all() or not np.isfinite(y).all():
        raise ValueError("invalid observations or nominal propensity")
    if (
        not np.isfinite(odds)
        or odds < 1
        or not 0 < alpha < 1
        or not isinstance(bins, int)
        or not 1 <= bins <= 20
    ):
        raise ValueError("invalid odds band, alpha or group count")
    if endpoint != "rmst" and (event is not None or horizon is not None):
        raise ValueError("unexpected survival fields")
    if endpoint == "binary":
        if bounds is not None or not np.isin(y, [0, 1]).all():
            raise ValueError("binary outcomes must be observed")
        bounds = (0.0, 1.0)
        lower = upper = y
    elif endpoint == "continuous":
        if bounds is None:
            raise ValueError("need prespecified finite support for each potential outcome")
        lower = upper = y
    elif endpoint == "rmst":
        e = np.asarray(event)
        if (
            bounds is not None
            or e.shape != (n,)
            or not np.isin(e, [0, 1]).all()
            or horizon is None
            or not np.isfinite(horizon)
            or horizon <= 0
            or (y < 0).any()
        ):
            raise ValueError("invalid horizon, time or event indicator")
        bounds = (0.0, float(horizon))
        lower = np.minimum(y, horizon)
        upper = np.where(e == 1, lower, float(horizon))
    else:
        raise ValueError("unknown endpoint")
    if (
        np.shape(bounds) != (2,)
        or not np.isfinite(bounds).all()
        or not bounds[0] < bounds[1]
        or np.any(lower < bounds[0])
        or np.any(upper > bounds[1])
    ):
        raise ValueError("bad potential outcome bounds")
    ref = None if reference is None else np.asarray(reference, dtype=float)
    for v in (pred, ref):
        if v is not None and (
            v.shape != (n, 2)
            or not np.isfinite(v).all()
            or (v < bounds[0]).any()
            or (v > bounds[1]).any()
        ):
            raise ValueError("predictions must be aligned and within bounds")
    result = {
        "n": n,
        "counts": np.bincount(a.astype(int), minlength=2).tolist(),
        "endpoint": endpoint,
        "support": list(map(float, bounds)),
        "odds_factor": float(odds),
        "incomplete": int((lower != upper).sum()),
        "pointwise_alpha": float(alpha),
        "requires": "Independent patients, externally fixed predictions and nominal probabilities, true treatment odds given both potential outcomes within the specified factor, and correct response bounds.",
    }

    def part(v, j):
        return v[:, j] if j < 2 else v[:, 1] - v[:, 0]

    values = intervals(pred, a, lower, upper, p, odds, bounds)
    for j, key in enumerate(("mu0", "mu1", "effect")):
        result[key] = quantity(
            part(pred, j), next(values), None if ref is None else part(ref, j), bins, alpha
        )
    return result


def analyze(a):
    obj = json.loads(a.predictions.read_text())
    patients = index(obj["patients"])
    endpoint = obj["endpoint"]
    with a.outcomes.open() as f:
        obs = index(json.loads(row) for row in f)
    if patients.keys() != obs.keys():
        raise ValueError("patients must match exactly")
    fields = {"id", "treatment", "y", "probability"}
    if endpoint == "rmst":
        fields.add("event")
    if not all(set(r) == fields for r in obs.values()):
        raise ValueError("unexpected observation fields")

    def readout(key):
        return [obs[k][key] for k in patients]

    def estimates(source):
        if patients.keys() != source.keys():
            raise ValueError("mismatched references")
        return [[source[k]["mu0"], source[k]["mu1"]] for k in patients]

    ref = None
    if a.reference:
        other = json.loads(a.reference.read_text())
        if other["endpoint"] != endpoint or other["horizon"] != obj["horizon"]:
            raise ValueError("incompatible endpoints")
        ref = estimates(index(other["patients"]))
    result = stress(
        estimates(patients),
        readout("treatment"),
        readout("y"),
        readout("probability"),
        endpoint=endpoint,
        horizon=obj["horizon"],
        event=readout("event") if endpoint == "rmst" else None,
        odds=a.assume_odds_factor,
        reference=ref,
        bins=a.bins,
        bounds=a.bounds,
        alpha=a.alpha,
    )
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    fd = os.open(a.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    print("Saved sensitivity intervals conditional on the specified assumptions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("outcomes", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--bins", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--bounds", type=float, nargs=2, metavar=("LOWER", "UPPER"))
    parser.add_argument(
        "--assume-odds-factor",
        type=float,
        required=True,
        help="Hypothetical maximum factor by which true treatment odds given both potential outcomes differ from the supplied odds, in either direction. Use 1 for known independent Bernoulli assignment.",
    )
    analyze(parser.parse_args())
