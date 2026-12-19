"""Summarize the independent-seed measurement studies without merging patients."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .proxy_study import summarize


def stack(folder, pattern, expected):
    files = sorted(folder.glob(pattern))
    if len(files) != expected:
        raise ValueError(f"missing or extra study blocks, got {len(files)}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def proxies(root, dst):
    data = stack(root, "trial_*.csv", 64)
    keys = ["n", "d", "case", "outcome", "law", "method"]
    if (
        data.duplicated(keys + ["seed"]).any()
        or set(data.seed) != set(range(1000, 1064))
        or len(data) != 64 * 1296
        or not np.isfinite(data.select_dtypes("number")).all().all()
    ):
        raise ValueError("incomplete repeated-report experiment")
    full = summarize(data, keys)
    full.to_csv(dst / "reports.csv", index=False)
    mean = summarize(data, ["n", "outcome", "case", "method"])
    mean.to_csv(dst / "reports_pooled.csv", index=False)
    states = data.drop_duplicates(["n", "d", "seed", "case"]).copy()
    states["matched"] = states.groups == 2**states.d
    states.groupby(["n", "d", "case"])[["axes", "groups", "matched"]].mean().to_csv(
        dst / "reports_groups.csv"
    )
    # Paired RMSE comparison. Sample independent populations and retain
    # all the laws, conditions and patient counts for the same seed.
    rng = np.random.default_rng(9071)
    take = rng.integers(64, size=(4000, 64))
    result = []
    for key, sub in data.groupby(["n", "case", "outcome"]):
        for method in ("latent", "transport"):
            row = dict(zip(["n", "case", "outcome"], key, strict=True), method=method)
            for tag, field in (("cate", "cate2"), ("arm", "arm2"), ("ate", "ate2")):
                x = sub.assign(ate2=sub.avg**2).groupby(["seed", "method"])[field].mean().unstack()

                def ratio(values, method=method):
                    return np.sqrt(values[method].mean() / values["reported"].mean())

                ref = x.reported.to_numpy()[take].mean(1)
                alt = x[method].to_numpy()[take].mean(1)
                row[tag] = ratio(x)
                row[tag + "_lo"], row[tag + "_hi"] = np.quantile(np.sqrt(alt / ref), [0.025, 0.975])
            result.append(row)
    pd.DataFrame(result).to_csv(dst / "reports_paired.csv", index=False)


def temporal(root, trial, dst):
    full = stack(root, "*.csv", 960)
    soft = stack(trial, "trial_*.csv", 64)
    a = ["setting", "T", "view", "amplitude", "seed"]
    b = ["setting", "t", "method", "amplitude", "seed"]
    if (
        len(full) != 960 * 6
        or len(soft) != 960 * 4 * 4
        or full.duplicated(a).any()
        or soft.duplicated(b).any()
    ):
        raise ValueError("incomplete temporal results")
    hard = full[full.view == "temporal"].rename(columns={"T": "t"})
    ix = ["setting", "t", "seed", "amplitude"]
    z = hard.merge(soft[soft.method == "hard"], on=ix, validate="one_to_one")
    if len(z) != len(hard) or not np.allclose(z.mse_x, z.mse_y, rtol=1.0e-9, atol=1.0e-12):
        raise ValueError("search results changed in matched trial")
    for name, frame, group in (("timing", full, a[:-1]), ("smooth", soft, b[:-1])):
        if not (frame.groupby(group).size() == 64).all():
            raise ValueError("wrong seed count")
        means = frame.groupby(group).mean(numeric_only=True).drop(columns="seed")
        means["mse_se"] = frame.groupby(group).mse.sem()
        avg = means.reset_index()
        amp2 = avg.amplitude.where(avg.amplitude > 0) ** 2
        avg["gain"] = 100 * (1.0 - avg.mse / amp2)
        avg["gain_se"] = 100 * avg.mse_se / amp2
        avg["rmse"] = 100 * np.sqrt(avg.mse)
        avg.to_csv(dst / (name + ".csv"), index=False)
    rows = []
    rng = np.random.default_rng(701384)
    take = rng.integers(64, size=(4000, 64))
    for key, sub in soft.groupby(["setting", "t", "amplitude"]):
        x = sub.pivot(index="seed", columns="method", values="mse")
        delta = x.soft - x.hard
        row = dict(zip(["setting", "t", "amplitude"], key, strict=True), mse_diff=delta.mean())
        row["lo"], row["hi"] = np.quantile(delta.to_numpy()[take].mean(1), [0.025, 0.975])
        rows.append(row)
    pd.DataFrame(rows).to_csv(dst / "smooth_paired.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--reports", type=Path)
    p.add_argument("--times", type=Path)
    p.add_argument("--soft", type=Path)
    a = p.parse_args()
    if bool(a.soft) != bool(a.times) or not (a.reports or a.times):
        p.error("provide reports or both temporal trials")
    a.out.mkdir(parents=True, exist_ok=True)
    if a.reports:
        proxies(a.reports, a.out)
    if a.times:
        temporal(a.times, a.soft, a.out)
