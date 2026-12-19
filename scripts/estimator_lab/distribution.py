"""Audit the treatment and outcome ranges the study model actually saw.

Regenerate the factual samples and verify their identifying statistics
against the saved fitting files. No learning code imports this script.
We estimate both arm means using the independent randomized sample.
Each patient contributes only their assigned outcome.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.study import ENDPOINTS

from . import broad_data, broad_factual, support_data, support_factual


def describe(episode):
    s = episode.context
    a = episode.assigned
    y = episode.response
    if not np.isin(a, [0, 1]).all() or not np.isfinite(y).all() or len(a) != len(y):
        raise ValueError("invalid randomized sample")
    units = s.y.std() if s.outcome == "continuous" else s.unit
    if units <= 1.0e-6 or min(a.sum(), len(a) - a.sum()) < 2:
        raise ValueError("insufficient randomized sample or variation")
    g0 = y[a == 0]
    g1 = y[a == 1]
    se2 = g0.var(ddof=1) / len(g0) + g1.var(ddof=1) / len(g1)
    return {
        "endpoint": s.outcome,
        "n": s.n,
        "p": s.x.shape[1],
        "embedded": s.embedded,
        "proportion": s.a.mean(),
        "randomized": a.mean(),
        "observed": s.y.mean(),
        "randomized_n": len(y),
        "horizon": s.unit if s.outcome == "rmst" else np.nan,
        "missing": np.isnan(s.x).mean(),
        "unit": units,
        "control": g0.mean(),
        "treated": g1.mean(),
        "contrast": (g1.mean() - g0.mean()) / units,
        "noise": se2 / units**2,
        "minority": int(min(s.a.sum(), s.n - s.a.sum())),
        "early_censor": np.mean((s.event == 0) & (s.y < s.unit)) if s.event is not None else 0.0,
    }


def produce(part, parts, primary, secondary, out):
    out.mkdir(exist_ok=True, parents=True)
    path = out / f"part_{part}.csv"
    if not 0 <= part < parts or path.exists() or min(primary, secondary) < 1:
        raise ValueError("invalid run or output already exists")
    t = time.monotonic()
    rows = []
    for source, n, gen in [
        ("broad", primary, broad_data.generate),
        ("limited", secondary, support_data.sample),
    ]:
        for i in range(part, n, parts):
            rows.append(dict(source=source, index=i, **describe(gen(i))))
            if len(rows) % 250 == 0:
                print(part, source, i, len(rows), round(time.monotonic() - t, 1), flush=True)
    pd.DataFrame(rows).to_csv(path, index=False, mode="x")


def load(d, n, path, digest, seed):
    selection = d.sort_values("index").reset_index(drop=True)
    np.testing.assert_array_equal(selection["index"].values, np.arange(n))
    info = []
    for start in range(0, n, 8):
        with np.load(path / f"block_{start:06}.npz", allow_pickle=False) as z:
            if str(z["digest"]) != digest:
                raise ValueError("different generator or fitting routine")
            np.testing.assert_array_equal(z["index"], np.arange(start, min(start + 8, n)))
            info.append(z["info"])
    info = np.vstack(info)
    np.testing.assert_array_equal(selection.endpoint, np.asarray(ENDPOINTS)[info[:, 0].astype(int)])
    np.testing.assert_allclose(
        selection[["n", "p", "embedded", "proportion", "randomized", "observed"]],
        info[:, 1:7],
        atol=2.0e-12,
        rtol=2.0e-12,
    )
    hold = np.random.default_rng(seed).random(n) < 0.18
    selection["role"] = np.where(
        info[:, -1] == 0, "unsupported", np.where(hold, "validation", "fitting")
    )
    selection["baseline"] = np.where(
        selection.endpoint == "continuous", selection.control, selection.control / selection.unit
    )
    selection["one"] = np.where(
        selection.endpoint == "continuous", selection.treated, selection.treated / selection.unit
    )
    return selection


def audit(a):
    d = pd.concat([pd.read_csv(a.raw / f"part_{i}.csv") for i in range(a.parts)], ignore_index=True)
    frame = pd.concat(
        [
            load(d[d.source == "broad"], a.primary, a.broad, broad_factual.fingerprint(), 7102),
            load(
                d[d.source == "limited"],
                a.secondary,
                a.support,
                support_factual.fingerprint(),
                536834,
            ),
        ],
        ignore_index=True,
    )
    if len(d) != len(frame):
        raise ValueError("unexpected episodes")
    a.out.mkdir(exist_ok=False, parents=True)
    frame.groupby(["role", "source", "endpoint"]).size().rename("count").to_csv(
        a.out / "allocation.csv"
    )
    fitting = frame[frame.role == "fitting"]
    rows = []
    for (source, endpoint), v in list(fitting.groupby(["source", "endpoint"])) + [
        (("all", k), v) for k, v in fitting.groupby("endpoint")
    ]:
        for col in [
            "n",
            "p",
            "embedded",
            "proportion",
            "minority",
            "missing",
            "randomized_n",
            "randomized",
            "baseline",
            "one",
            "contrast",
            "early_censor",
            "unit",
        ]:
            values = v[col]
            if col == "early_censor" and endpoint != "rmst":
                continue
            q = np.quantile(values, [0, 0.01, 0.10, 0.25, 0.5, 0.75, 0.90, 0.99, 1])
            rows.append(
                {
                    "source": source,
                    "endpoint": endpoint,
                    "metric": col,
                    "studies": len(v),
                    "mean": values.mean(),
                    "sd": values.std(),
                    "minimum": q[0],
                    "p01": q[1],
                    "p10": q[2],
                    "p25": q[3],
                    "median": q[4],
                    "p75": q[5],
                    "p90": q[6],
                    "p99": q[7],
                    "maximum": q[8],
                    "adjusted_sd": np.sqrt(max(0.0, values.var() - v.noise.mean()))
                    if col == "contrast"
                    else np.nan,
                }
            )
    pd.DataFrame(rows).to_csv(a.out / "ranges.csv", index=False)
    fitting.groupby(["source", "horizon"]).size().rename("count").to_csv(a.out / "followup.csv")
    sizes = pd.cut(fitting.n, [0, 500, 1000, 2000, 5000, 10000, 20000, np.inf], right=True)
    cols = pd.cut(fitting.p, [0, 32, 64, 128, 256, 500, np.inf], right=True)
    pd.crosstab(sizes, cols, dropna=False).to_csv(a.out / "scope.csv")
    print(frame.groupby("role").size().to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", type=int, nargs="?")
    p.add_argument("--parts", type=int, default=4)
    p.add_argument("--raw", type=Path, default=Path("lab/sampling"))
    p.add_argument("--out", type=Path, default=Path("lab/distribution"))
    p.add_argument("--broad", type=Path, default=Path("lab/broad"))
    p.add_argument("--support", type=Path, default=Path("lab/support"))
    p.add_argument("--primary", type=int, default=16384)
    p.add_argument("--secondary", type=int, default=6144)
    a = p.parse_args()
    if a.part is None:
        audit(a)
    else:
        produce(a.part, a.parts, a.primary, a.secondary, a.raw)
