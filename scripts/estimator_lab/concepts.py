"""Learn general pretreatment measurement proxies on unrelated synthetic cancers.

Supervise all 70 disease-independent recorded variables. There is no
intervention label, outcome, propensity, role or study generator in this fit.
Only note features (optionally also measured structured events) reach the
resulting encoder in a new cohort.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from .history import DEVELOP, cohorts, normalize


def regress(x, y, mask, ridge=0.02):
    """Several targets have identical observation masks. Share their normal equations."""
    if len(x) != len(y) or not np.isfinite(x).all():
        raise ValueError("invalid matrix")
    intercept = np.zeros(y.shape[1])
    coefs = np.zeros((x.shape[1], y.shape[1]))
    patterns = {}
    for i in range(y.shape[1]):
        use = mask & np.isfinite(y[:, i])
        if not use.any():
            raise ValueError("no training measurements")
        patterns.setdefault(np.packbits(use).tobytes(), []).append(i)
    for same in patterns.values():
        use = mask & np.isfinite(y[:, same[0]])
        predictors = x[use]
        targets = y[use][:, same]
        mx = predictors.mean(0)
        predictors -= mx
        gram = predictors.T @ predictors
        gram.flat[:: len(gram) + 1] += len(predictors) * ridge
        coefs[:, same] = solve(gram, predictors.T @ targets, assume_a="pos")
        intercept[same] = targets.mean(0) - mx @ coefs[:, same]
    return intercept, coefs


def recover(x, params):
    z = np.clip((x - params["center"]) / params["scale"], -6.0, 6.0)
    return (z @ params["beta"] + params["offset"]).clip(params["low"], params["high"])


def fit(x, y, keep):
    z, center, scale = normalize(x, keep)
    offset, beta = regress(z, y, keep)
    low = np.nanmin(y[keep], axis=0)
    high = np.nanmax(y[keep], axis=0)
    parms = {
        "center": center,
        "scale": scale,
        "offset": offset,
        "beta": beta,
        "low": low,
        "high": high,
    }
    return parms, (z @ beta + offset).clip(low, high).astype(np.float32)


def metrics(pred, truth):
    good = np.isfinite(truth)
    if np.sum(good) < 2 or np.std(truth[good]) < 1.0e-8:
        return {}
    p = pred[good].astype(float)
    y = truth[good]
    pearson = np.corrcoef(p, y)[0, 1] if p.std() > 0 else 0.0
    return {
        "correlation": float(pearson),
        "r2": float(1.0 - np.mean((p - y) ** 2) / y.var()),
        "n": len(y),
    }


def run(root, features):
    meta, _, keep, groups = cohorts(root)
    ids = np.concatenate([groups[k] for k in DEVELOP])
    if keep[ids].any():
        raise ValueError("cohort overlap")
    raw = root / "train"
    y = np.load(raw / "documented.fp64.npy", mmap_mode="r")[:, :70]
    left = np.load(features / "notes.npy", mmap_mode="r")
    structured = np.column_stack(
        [np.load(raw / f"{k}.fp32.npy") for k in ("x_struct", "x_presence")]
    )
    result = {}
    for mode, x in [("text", left), ("history", np.column_stack([left, structured]))]:
        print("training", mode, int(keep.sum()), x.shape[1], flush=True)
        params, pred = fit(x, y, keep)
        np.testing.assert_allclose(
            recover(x[ids[:200]], params), pred[ids[:200]], rtol=1.0e-6, atol=1.0e-5
        )
        np.savez_compressed(features / (mode + "_encoder.npz"), **params)
        np.save(features / (mode + "_proxy.npy"), pred)
        result[mode] = {
            name: metrics(pred[ids, j], y[ids, j])
            for j, name in enumerate(meta["documented_columns"][:70])
        }
        scores = [v["r2"] for v in result[mode].values() if v]
        print(
            mode,
            "median R2",
            np.median(scores),
            "above .5",
            int(sum(v > 0.5 for v in scores)),
            flush=True,
        )
    (features / "measurement_recovery.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("features", type=Path)
    a = p.parse_args()
    run(a.root, a.features)
