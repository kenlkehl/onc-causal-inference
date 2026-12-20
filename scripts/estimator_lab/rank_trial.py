"""Estimate whether a frozen ranking finds differences in treatment benefit.

Requires a held-out study, known Bernoulli randomization probabilities and
independent patients. Predictions, thresholds and all analysis choices must be
fixed before looking at assignment or response. No model fitting occurs.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from . import rank_bounds, trial_check


def inputs(pred, a, y, p, endpoint, horizon, event, bounds, ref):
    model = np.asarray(pred, dtype=float)
    a, y, p = (np.asarray(u, dtype=float) for u in (a, y, p))
    if model.ndim != 2 or model.shape[1] != 2 or len(model) < 2:
        raise ValueError("two predictions per participant required")
    n = len(model)
    if (
        a.shape != (n,)
        or p.shape != (n,)
        or y.shape != (n,)
        or not np.isin(a, [0, 1]).all()
        or not np.isfinite(y).all()
        or not ((0 < p) & (p < 1)).all()
    ):
        raise ValueError("invalid outcomes, assignments or randomization probabilities")
    if endpoint not in ("binary", "continuous", "rmst"):
        raise ValueError("invalid endpoint")
    if endpoint != "continuous" and bounds is not None:
        raise ValueError("only continuous outcomes accept declared bounds")
    if endpoint == "binary":
        bounds = (0.0, 1.0)
        if not np.isin(y, [0.0, 1.0]).all():
            raise ValueError("invalid binary outcome")
    if endpoint == "rmst":
        e = np.asarray(event)
        if (
            horizon is None
            or not np.isfinite(horizon)
            or not horizon > 0
            or e.shape != (n,)
            or not np.isin(e, [0, 1]).all()
            or y.min() < 0
        ):
            raise ValueError("invalid follow-up")
        bounds = (0.0, float(horizon))
        low = np.minimum(y, horizon)
        high = np.where(e == 1, low, horizon)
    else:
        if event is not None or horizon is not None:
            raise ValueError("unexpected survival information")
        low = high = y
    candidate = {"candidate": model}
    if ref is not None:
        candidate["reference"] = np.asarray(ref, dtype=float)
    if any(
        m.shape != model.shape or not np.isfinite(m).all() for m in candidate.values()
    ):
        raise ValueError("unmatched forecasts")
    if bounds is not None:
        if (
            np.shape(bounds) != (2,)
            or not np.isfinite(bounds).all()
            or not bounds[0] < bounds[1]
            or low.min() < bounds[0]
            or high.max() > bounds[1]
        ):
            raise ValueError("incompatible prespecified limits")
        if endpoint != "continuous" and any(
            x.min() < bounds[0] or x.max() > bounds[1] for x in candidate.values()
        ):
            raise ValueError("forecasts outside outcome domain")
    return candidate, a, low, high, p, bounds


def comparison(candidate, direction, cutoff):
    signs = {"higher": 1.0, "lower": -1.0}
    if direction not in signs:
        raise ValueError("specify higher or lower utility")
    sign = signs[direction]
    weights = {}
    forecast = {}
    for name, arm in candidate.items():
        diff = arm[:, 1] - arm[:, 0]
        score = sign * diff
        weights[name] = {
            k: sign * w for k, w in rank_bounds.weights(score, cutoff).items()
        }
        forecast[name] = {
            k: float(w @ diff / len(diff)) for k, w in weights[name].items()
        }
    if "reference" in weights:
        weights["paired"] = {
            k: w - weights["reference"][k] for k, w in weights["candidate"].items()
        }
        # Neither side estimates the other forecast's true value. A difference
        # of the two self-assessments is not a prospective paired forecast.
        forecast["paired"] = {k: None for k in weights["paired"]}
    return weights, forecast


def effect_residual(anchor, a, low, high, p, bounds):
    arm = a.astype(int)
    b = anchor[np.arange(len(a)), arm]
    z = np.where(arm == 1, 1.0 / p, -1.0 / (1.0 - p))
    left, right = z * (low - b), z * (high - b)
    cover = None
    if bounds is not None:
        x, y = bounds
        # Take the entire range over both assignments, even if y is observed.
        bottom = np.minimum((x - anchor[:, 1]) / p, (anchor[:, 0] - y) / (1 - p))
        top = np.maximum((y - anchor[:, 1]) / p, (anchor[:, 0] - x) / (1 - p))
        cover = bottom, top
    return np.minimum(left, right), np.maximum(left, right), cover


def summary(w, known, residual, bounds, delta):
    n = len(w)
    lo, hi, cover = residual
    left = np.minimum(w * lo, w * hi)
    right = np.maximum(w * lo, w * hi)
    value = w @ known / n
    intervals = [float(value + left.mean()), float(value + right.mean())]
    complete = np.array_equal(left, right)
    result = {
        "estimate": intervals[0] if complete else None,
        "completion_range": intervals,
        "se": float(np.std(left, ddof=1) / np.sqrt(n)) if complete else None,
        "simultaneous95": None,
    }
    if bounds is not None:
        a, b = cover
        support = (bounds[1] - bounds[0]) * np.abs(w).mean()
        low, high = rank_bounds.limits(
            left, right, np.minimum(w * a, w * b), np.maximum(w * a, w * b), delta
        )
        ci = [max(-support, value + low), min(support, value + high)]
        if ci[0] > ci[1]:
            # A confidence procedure can produce an empty intersection on
            # its failure event. Report the full range in this rare case.
            ci = [-support, support]
            result["empty_intersection"] = True
        result["simultaneous95"] = [float(v) for v in ci]
    return result


def evaluate(
    pred,
    treatment,
    y,
    probability,
    *,
    endpoint,
    direction,
    horizon=None,
    event=None,
    reference=None,
    cutoff=None,
    bounds=None,
):
    """Compare fixed rankings, with signed utility defined before evaluation."""
    candidate, a, lo, hi, p, bounds = inputs(
        pred, treatment, y, probability, endpoint, horizon, event, bounds, reference
    )
    w, forecast = comparison(candidate, direction, cutoff)
    # Share one fixed augmentation across all rankings and their differences.
    center = np.mean(list(candidate.values()), axis=0)
    if bounds is not None:
        center = np.clip(center, *bounds)
    known = center[:, 1] - center[:, 0]
    residual = effect_residual(center, a, lo, hi, p, bounds)
    tests = sum(map(len, w.values()))
    result = {
        "endpoint": endpoint,
        "horizon": horizon,
        "bounds": bounds,
        "direction": direction,
        "n": len(a),
        "incomplete": int((lo < hi).sum()),
        "tests": tests,
        "threshold": cutoff,
        "assignment_counts": np.bincount(a.astype(int), minlength=2).tolist(),
        "probability_range": [float(p.min()), float(p.max())],
    }
    for name, rows in w.items():
        result[name] = {
            key: {
                "predicted": forecast[name][key],
                **summary(v, known, residual, bounds, 0.05 / tests),
            }
            for key, v in rows.items()
        }
    return result


def analyze(a):
    first = json.loads(a.predictions.read_text())
    patients = trial_check.index(first["patients"])
    with a.outcomes.open() as f:
        obs = trial_check.index(json.loads(line) for line in f)
    if patients.keys() != obs.keys():
        raise ValueError("all randomized patients must be present")
    keys = {"id", "treatment", "probability", "y"}
    if first["endpoint"] == "rmst":
        keys.add("event")
    if any(set(row) != keys for row in obs.values()):
        raise ValueError("incorrect randomized outcome fields")

    def predictions(source):
        if source.keys() != patients.keys():
            raise ValueError("mismatched forecasts")
        return [[source[k]["mu0"], source[k]["mu1"]] for k in patients]

    alternative = None
    if a.reference:
        other = json.loads(a.reference.read_text())
        if any(other[k] != first[k] for k in ("endpoint", "horizon")):
            raise ValueError("different outcome definitions")
        alternative = predictions(trial_check.index(other["patients"]))

    def column(k):
        return [obs[i][k] for i in patients]

    out = evaluate(
        predictions(patients),
        column("treatment"),
        column("y"),
        column("probability"),
        endpoint=first["endpoint"],
        direction=a.better,
        horizon=first["horizon"],
        event=column("event") if "event" in keys else None,
        reference=alternative,
        cutoff=a.threshold,
        bounds=a.bounds,
    )
    text = json.dumps(out, allow_nan=False, indent=2) + "\n"
    file = os.open(a.out, os.O_WRONLY | os.O_EXCL | os.O_CREAT, 0o600)
    with os.fdopen(file, "w") as f:
        f.write(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictions", type=Path)
    p.add_argument("outcomes", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--better", choices=("higher", "lower"), required=True)
    p.add_argument(
        "--bounds",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        help="A priori limits for continuous outcomes.",
    )
    p.add_argument(
        "--threshold",
        type=float,
        help="Choose arm 1 above this prespecified predicted gain.",
    )
    p.add_argument(
        "--independent-randomization",
        action="store_true",
        required=True,
        help="Confirm independent patients, known Bernoulli probabilities and frozen forecasts.",
    )
    analyze(p.parse_args())
