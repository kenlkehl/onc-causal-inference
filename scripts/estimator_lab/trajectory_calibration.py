"""How well does the reader know when its reconstruction is reliable?

Use the structured partner only after saving every prediction. Ties at the
median are assigned to the upper half, as in the historical log loss.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from oci.representation_lab import trajectory_posterior as tp

from . import trajectory_fit as fit
from . import trajectory_project as project
from .history import DEVELOP

PRODUCTS = 1024


def constant_direction(x, n):
    """Leave directions unchanged but remove variation in confidence.

    Use a separate magnitude for each sign of each feature, averaging
    only predictions on the context patients. For an unseen sign use
    the context mean magnitude of the feature.
    """
    if not 1 <= n < len(x) or not (np.abs(x) <= 1.000001).all():
        raise ValueError("wrong input or context size")
    avg = np.abs(x[:n]).mean(0)
    z = np.empty_like(x, dtype=float)
    for mask, sign in ((x >= 0, 1), (x < 0, -1)):
        keep = mask[:n]
        count = keep.sum(0)
        center = np.where(
            count > 0, np.abs(x[:n] * keep).sum(0) / np.maximum(count, 1), avg
        )
        np.copyto(z, np.broadcast_to(sign * center, x.shape), where=mask)
    return z


def triplets(names, degree, seed, count=PRODUCTS):
    if not 1 <= degree <= min(3, len(names)):
        raise ValueError("invalid interaction order")
    if degree == 1:
        return np.arange(len(names) * tp.WIDTH)[:, None]
    rng = np.random.default_rng([seed, degree])
    # Independently pick different measurement types, then a coordinate
    # of each. Neither the recovered labels nor the outcomes affect this list.
    channels = np.argsort(rng.random((count, len(names))), axis=1)[:, :degree]
    return channels * tp.WIDTH + rng.integers(0, tp.WIDTH, channels.shape)


def crossing(x, indices):
    matrix = x.reshape(len(x), -1)
    return np.prod(matrix[:, indices], axis=2, dtype=float)


def entries(site, mode, tag, degree, x, y):
    valid = np.isfinite(y)
    size = int(valid.sum())
    if size < 1 or not np.isfinite(x[valid]).all():
        raise ValueError("no measurements")
    a, b = x[valid], y[valid]
    row = {
        "cohort": site,
        "view": mode,
        "method": tag,
        "degree": degree,
        "cases": size,
        "loss": float(np.mean((a - b) ** 2)),
        "base": float(np.mean(b * b)),
        "estimate": float(a.mean()),
        "target": float(b.mean()),
        "norm": float(np.mean(a * a)),
        "cross": float(np.mean(a * b)),
    }
    bins = []
    if degree:
        prob = (a.clip(-1, 1) + 1) / 2
        bucket = (prob * 10).astype(int).clip(0, 9)
        size = np.bincount(bucket, minlength=10)
        predicted = np.bincount(bucket, weights=prob, minlength=10)
        actual = np.bincount(bucket, weights=(b + 1) / 2, minlength=10)
        row["gap_squared"] = float(
            np.sum((predicted - actual) ** 2 / np.maximum(size, 1)) / size.sum()
        )
        for j in np.flatnonzero(size):
            bins.append(
                {
                    "cohort": site,
                    "view": mode,
                    "method": tag,
                    "degree": degree,
                    "bin": int(j),
                    "cases": int(size[j]),
                    "predicted": float(predicted[j] / size[j]),
                    "observed": float(actual[j] / size[j]),
                }
            )
    return row, bins


def compare(site, mode, keys, data, targets, n):
    project.verify(data, targets.shape)
    if targets.shape != (len(targets), len(keys), tp.WIDTH) or not 1 <= n < len(
        targets
    ):
        raise ValueError("different channels or population")
    percentile = targets[n:]
    y = 2 * percentile - 1
    true_sign = np.where(np.isfinite(y), np.where(y >= 0, 1.0, -1.0), np.nan)
    for k in ("rank", "plugin"):
        yield entries(site, mode, k, 0, data[k][n:], y)
    scores = {
        "hard": data["hard"][n:],
        "constant": constant_direction(data["soft"], n)[n:],
        "soft": data["soft"][n:],
        "plugin": np.sign(data["plugin"][n:]),
    }
    for order in (1, 2, 3):
        idx = triplets(keys, order, fit.SEED + DEVELOP.index(site))
        truth = crossing(true_sign, idx)
        for tag, estimates in scores.items():
            yield entries(site, mode, tag, order, crossing(estimates, idx), truth)


def summarize(df):
    records = []
    for (mode, tag, degree), part in df.groupby(["view", "method", "degree"]):
        if set(part.cohort) != set(DEVELOP) or len(part) != len(DEVELOP):
            raise ValueError("missing cohort")
        m = part.mean(numeric_only=True)
        variance = m.norm - m.estimate**2
        records.append(
            {
                "view": mode,
                "method": tag,
                "degree": degree,
                "cohorts": len(part),
                "cases": int(part.cases.sum()),
                "gain": 100 * (1 - m.loss / m.base),
                "mse": m.loss,
                "slope": (m.cross - m.estimate * m.target) / variance
                if variance > 1e-10
                else np.nan,
                "calibration": np.sqrt(m.gap_squared) if degree else np.nan,
            }
        )
    return pd.DataFrame(records)


def main(a):
    for site in DEVELOP:
        for mode in fit.DROPS:
            project.forecasts(a.out, site, mode)
    scores = []
    bins = []
    for site in DEVELOP:
        for mode in fit.DROPS:
            ids, names, data = project.forecasts(a.out, site, mode)
            reference = fit.companion(a.series, "develop", site, ids)
            truth = tp.prepare(reference, fit.N, keys=names).percentiles
            for summary, profile in compare(site, mode, names, data, truth, fit.N):
                scores.append(summary)
                bins.extend(profile)
    path = a.out / "summary"
    path.mkdir(exist_ok=True, parents=True)
    df = pd.DataFrame(scores)
    df.to_csv(path / "measurement_by_cohort.csv", index=False)
    pd.DataFrame(bins).to_csv(path / "calibration.csv", index=False)
    brief = summarize(df)
    brief.to_csv(path / "measurement.csv", index=False)
    print(len(scores), len(bins), len(brief))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--series", type=Path, default=Path("lab/series/data"))
    main(p.parse_args())
