"""Score predictions outside the estimator, after inference has completed."""

import hashlib

import numpy as np


def fingerprint(ex):
    s = ex.study
    h = hashlib.sha256(str((s.outcome, s.embedded, s.horizon, ex.unit)).encode())
    for x in (s.x, s.a, s.y, s.event, s.query, ex.target):
        if x is not None:
            h.update(np.asarray(x.shape, dtype="<i8").tobytes())
            h.update(np.asarray(x, dtype="<f8").tobytes())
    return h.hexdigest()


def calibration(pred, truth):
    err = pred - truth
    # Equal-count bins with ties kept together. A constant predictor has one bin.
    boundaries = np.unique(np.quantile(pred, np.linspace(0.1, 0.9, 9)))
    bin_id = np.searchsorted(boundaries, pred)
    size = np.bincount(bin_id)
    total = np.bincount(bin_id, weights=err)
    x = pred - pred.mean()
    y = truth - truth.mean()
    return {
        "mse": float(err @ err / len(err)),
        "bias": float(err.mean()),
        "pvar": float(x @ x / len(err)),
        "var": float(y @ y / len(err)),
        "cov": float(x @ y / len(err)),
        "calsq": float(np.sum(total**2 / np.maximum(1, size)) / len(err)),
        "cmse": float(np.var(err)),
        "ave": float(err.mean() ** 2),
    }


def score(pred, ex):
    s = ex.study
    if (
        pred.shape != (len(s.query), 2)
        or pred.shape != ex.target.shape
        or not np.isfinite(pred).all()
        or not np.isfinite(ex.target).all()
        or not ex.unit > 0
    ):
        raise ValueError("invalid prediction or target")
    if s.outcome != "continuous" and (pred.min() < -1.0e-6 or pred.max() > s.unit + 1.0e-6):
        raise ValueError("predicted means out of range")
    stats = {}
    for prefix, u, v in [
        ("c", pred[:, 0], ex.target[:, 0]),
        ("t", pred[:, 1], ex.target[:, 1]),
        ("d", pred[:, 1] - pred[:, 0], ex.target[:, 1] - ex.target[:, 0]),
    ]:
        stats.update({prefix + k: b for k, b in calibration(u / ex.unit, v / ex.unit).items()})
    return stats


def metrics(m, unit=100.0):
    def root(key):
        return unit * np.sqrt(m[key])

    def ratio(k, j):
        return m[k] / m[j] if m[j] > 1.0e-10 else np.nan

    row = {
        "cate": root("dmse"),
        "avg": root("dave"),
        "bias": unit * m["dbias"],
        "within": root("dcmse"),
        "gain": 100 * (1.0 - ratio("dcmse", "dvar")),
        "sd": root("dvar"),
        "pred": root("dpvar"),
        "slope": ratio("dcov", "dpvar"),
        "arm": unit * np.sqrt(0.5 * (m["cmse"] + m["tmse"])),
        "cal": unit * np.sqrt(0.5 * (m["ccalsq"] + m["tcalsq"])),
    }
    for key in "ct":
        row.update(
            {
                key + "err": root(key + "mse"),
                key + "bias": unit * m[key + "bias"],
                key + "level": root(key + "ave"),
                key + "slope": ratio(key + "cov", key + "pvar"),
                key + "cal": root(key + "calsq"),
                key + "pred": root(key + "pvar"),
            }
        )
    return row


def long(paths):
    import json

    import pandas as pd

    arr = []
    for p in paths:
        for line in p.read_text().splitlines():
            r = json.loads(line)
            for name, val in r["scores"].items():
                arr.append({**r["labels"], "method": name, "sha": r["sha"], **val})
    df = pd.DataFrame(arr)
    if df.duplicated(["sha", "method"]).any():
        raise ValueError("duplicate method and study")
    return df


def summary(fr, keys=("ot", "method")):
    import pandas as pd

    result = []
    for g, v in fr.groupby(list(keys), dropna=False):
        if len(set(v.ot)) > 1:
            raise ValueError("do not pool different units")
        a = v.mean(numeric_only=True)
        result.append(
            {
                **dict(zip(keys, g, strict=True)),
                "cases": len(v),
                **metrics(a, 1.0 if v.ot.iloc[0] == "continuous" else 100.0),
            }
        )
    return pd.DataFrame(result)
