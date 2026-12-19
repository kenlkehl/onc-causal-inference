"""Score frozen estimators on independent randomized patients.

These are checks of group means, calibration and paired differences in
squared error. They neither identify individual counterfactual outcomes nor
provide intervals for individual causal effects. Do not substitute fitted
observational propensities for the trial randomization probabilities.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np


def summary(values, span=None):
    """One finite-sample 95% interval, conditional on features and predictors.

    Each independent summand has range at most span[i]. A sample standard
    error is also reported, including between-patient variation.
    """
    result = {"estimate": float(np.mean(values)), "se": None, "bound95": None}
    if len(values) > 1:
        result["se"] = float(np.std(values, ddof=1) / np.sqrt(len(values)))
    if span is not None:
        radius = float(np.linalg.norm(span) * np.sqrt(0.5 * np.log(40.0)) / len(values))
        result["bound95"] = [result["estimate"] - radius, result["estimate"] + radius]
    return result


def population(pred, delta, span, alternative, bins):
    # delta is pseudo-outcome minus the frozen prediction. Conditional
    # on the trial features and the predictions it has mean truth - pred.
    n = len(pred)
    d = pred - pred.mean()
    v = np.mean(d**2)
    bias = summary(-delta, span)
    results = {
        "predicted_mean": float(pred.mean()),
        "observed_mean": float((pred + delta).mean()),
        "error": bias,
        "predicted_sd": float(np.sqrt(v)),
        "slope": None,
    }
    # Use each model's own mean as a constant comparator. The effect
    # of a wrong cohort average cancels in this differential score.
    if v > 1.0e-14:
        results["slope"] = summary(1.0 + d * delta / v, None if span is None else abs(d) * span / v)
    for name, w in [
        ("gain_over_constant", d),
        ("gain_over_reference", None if alternative is None else pred - alternative),
    ]:
        if w is not None:
            results[name] = summary(
                w * (w + 2.0 * delta), None if span is None else 2.0 * abs(w) * span
            )
    cuts = np.unique(np.quantile(pred, np.arange(1, bins) / bins)) if bins > 1 else []
    where = np.searchsorted(cuts, pred)
    groups = []
    for j in np.unique(where):
        m = where == j
        groups.append(
            {
                "n": int(m.sum()),
                "predicted": float(pred[m].mean()),
                "observed": float((pred + delta)[m].mean()),
                "error": summary(-delta[m], None if span is None else span[m]),
            }
        )
    results["groups"] = groups
    if sum(t["n"] for t in groups) != n:
        raise ArithmeticError("incomplete calibration groups")
    return results


def evaluate(
    pred,
    treatment,
    y,
    probability,
    *,
    endpoint,
    reference=None,
    horizon=None,
    event=None,
    bins=5,
    censoring_bounds=False,
):
    """No training, model selection or probability estimation happens here."""
    pred = np.asarray(pred, dtype=float)
    a = np.asarray(treatment)
    y = np.asarray(y, dtype=float)
    p = np.asarray(probability, dtype=float)
    n = len(y)
    if pred.shape != (n, 2) or a.shape != (n,) or p.shape != (n,) or y.shape != (n,) or n < 2:
        raise ValueError("need one aligned trial row and two predictions per person")
    if not np.isin(a, [0, 1]).all() or not ((p > 0) & (p < 1)).all():
        raise ValueError("use binary assignment and its known randomization probability")
    if endpoint not in {"binary", "continuous", "rmst"} or not 1 <= bins <= 20:
        raise ValueError("invalid endpoint or group count")
    if not np.isfinite(y).all():
        raise ValueError("require complete observed outcomes")
    if reference is not None:
        reference = np.asarray(reference, dtype=float)
    if censoring_bounds and endpoint != "rmst":
        raise ValueError("censoring bounds require RMST")
    unit = None
    if endpoint == "rmst":
        event = np.asarray(event)
        if (
            horizon is None
            or not np.isfinite(horizon)
            or horizon <= 0
            or event.shape != (n,)
            or not np.isin(event, [0, 1]).all()
            or np.any(y < 0)
        ):
            raise ValueError("invalid horizon, time or event indicator")
        if not censoring_bounds and np.any((event == 0) & (y < horizon)):
            raise ValueError(
                "incomplete restricted survival time, do not drop or impute censored patients"
            )
        y = np.minimum(y, horizon)
        unit = float(horizon)
    elif horizon is not None or event is not None:
        raise ValueError("unexpected survival information")
    elif endpoint == "binary":
        if not np.isin(y, [0, 1]).all():
            raise ValueError("expected binary observations")
        unit = 1.0
    for item in (pred, reference):
        if item is not None:
            if item.shape != (n, 2) or not np.isfinite(item).all():
                raise ValueError("invalid predictions")
            if unit is not None and (item.min() < 0 or item.max() > unit):
                raise ValueError("arm prediction outside endpoint bounds")
    a = a.astype(float)
    residuals = np.column_stack(
        [(1.0 - a) * (y - pred[:, 0]) / (1.0 - p), a * (y - pred[:, 1]) / p]
    )
    spans = [None, None, None]
    if unit is not None:
        # AIPW effect residual uses just one arm per patient. Take the
        # range of the union of both arms' possible signed residuals.
        u = np.maximum((unit - pred[:, 1]) / p, pred[:, 0] / (1.0 - p))
        v = np.minimum(-pred[:, 1] / p, (pred[:, 0] - unit) / (1.0 - p))
        spans = [unit / (1.0 - p), unit / p, u - v]
    if censoring_bounds:
        from .trial_ranges import ranges

        return ranges(pred, a, y, event, p, unit, reference, bins, spans)
    out = {
        "n": n,
        "counts": np.bincount(a.astype(int), minlength=2).tolist(),
        "endpoint": endpoint,
        "horizon": horizon,
        "probability_range": [float(p.min()), float(p.max())],
    }

    def part(x, i):
        return x[:, i] if i < 2 else x[:, 1] - x[:, 0]

    for i, key in enumerate(("mu0", "mu1", "effect")):
        out[key] = population(
            part(pred, i),
            part(residuals, i),
            spans[i],
            None if reference is None else part(reference, i),
            bins,
        )
    return out


def index(rows):
    items = {}
    for row in rows:
        key = row["id"]
        if not isinstance(key, str) or not key.strip() or key in items:
            raise ValueError("need unique nonempty trial IDs")
        items[key] = row
    return items


def analyze(a):
    pred = json.loads(a.predictions.read_text())
    patients = index(pred["patients"])
    endpoint = pred["endpoint"]
    with a.outcomes.open() as f:
        rows = index(json.loads(line) for line in f)
    if patients.keys() != rows.keys():
        raise ValueError("trial patients must match exactly")
    fields = {"id", "treatment", "y", "probability"}
    if endpoint == "rmst":
        fields.add("event")
    if not all(set(v) == fields for v in rows.values()):
        raise ValueError("unexpected trial fields")

    def values(key):
        return [rows[k][key] for k in patients]

    def means(source):
        if patients.keys() != source.keys():
            raise ValueError("mismatched predictions")
        return [[source[k]["mu0"], source[k]["mu1"]] for k in patients]

    ref = None
    if a.reference:
        other = json.loads(a.reference.read_text())
        if other["endpoint"] != endpoint or other["horizon"] != pred["horizon"]:
            raise ValueError("mismatched outcomes")
        ref = means(index(other["patients"]))
    report = evaluate(
        means(patients),
        values("treatment"),
        values("y"),
        values("probability"),
        endpoint=endpoint,
        horizon=pred["horizon"],
        event=values("event") if "event" in fields else None,
        bins=a.bins,
        reference=ref,
        censoring_bounds=getattr(a, "censoring_bounds", False),
    )
    text = json.dumps(report, allow_nan=False, indent=2) + "\n"
    fd = os.open(a.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    print("Saved randomized validation statistics.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("predictions", type=Path)
    p.add_argument("outcomes", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--bins", type=int, default=5)
    p.add_argument(
        "--censoring-bounds",
        action="store_true",
        help="For RMST, enclose all possible completions of early right-censoring, with simultaneous uncertainty bands.",
    )
    p.add_argument(
        "--independent-randomization",
        action="store_true",
        required=True,
        help="Affirm independent Bernoulli assignment with known probabilities and frozen external predictions.",
    )
    analyze(p.parse_args())
