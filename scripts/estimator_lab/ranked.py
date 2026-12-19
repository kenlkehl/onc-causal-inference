"""Calibration by within-study predicted rank for the selected estimator."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import assess, calibration_bins, confirm


def read(root, family, code):
    rows = []
    for i in confirm.expected_blocks(family, "study"):
        todo = assess.expected(family, "study", i)
        source = root / family / "study" / f"block_{i}.jsonl"
        for line in source.read_text().splitlines():
            r = json.loads(line)
            labels = r["labels"]
            k = assess.key(labels)
            if k not in todo or r["experiment"] != code:
                raise ValueError("mismatched study")
            todo.remove(k)
            if not r["scored"]:
                if labels["ot"] != "rmst" or r["selected_curve"] is not None:
                    raise ValueError("unexpected omission")
                continue
            stats = r["scores"]["selected"]
            assess.validate(stats)
            calibration_bins.validate(r["selected_curve"], stats)
            scale = 1.0 if labels["ot"] == "continuous" else 100.0
            for key, profile in r["selected_curve"].items():
                p, t = (np.asarray(profile) * scale).T
                for j in range(10):
                    rows.append(
                        dict(
                            **labels,
                            component=key,
                            decile=j + 1,
                            pred=p[j],
                            truth=t[j],
                            pred_relative=p[j] - p.mean(),
                            truth_relative=t[j] - t.mean(),
                            gap=p[j] - t[j],
                            square=(p[j] - t[j]) ** 2,
                        )
                    )
        if todo:
            raise ValueError("missing cases")
    return pd.DataFrame(rows)


def tabulate(f, draws=4000, seed=72682):
    # Resample whole populations, all 10 deciles and laws jointly.
    cols = ["pred", "truth", "pred_relative", "truth_relative", "gap", "square"]
    x = f.groupby(["ot", "view", "component", "decile", "block"])[cols].agg(["sum", "count"])
    res = []
    for (ot, view, what), area in x.groupby(level=[0, 1, 2]):
        a = area.droplevel([0, 1, 2]).unstack(level="decile").sort_index()
        weights = np.random.default_rng(seed).multinomial(
            len(a), np.ones(len(a)) / len(a), size=draws
        )
        if a.isna().any().any() or a.shape[1] != 20 * len(cols):
            raise ValueError("incomplete deciles")
        n = a[("pred", "count")].values
        curves = {}
        for key in cols:
            y = a[(key, "sum")].values
            mean = y.sum(axis=0) / n.sum(axis=0)
            boot = (weights @ y) / (weights @ n)
            if key == "square":
                key = "rms"
                mean = np.sqrt(mean)
                boot = np.sqrt(boot)
            curves[key] = mean
            curves[key + "_lo"], curves[key + "_hi"] = np.quantile(boot, [0.025, 0.975], axis=0)
        out = pd.DataFrame(
            dict(
                ot=ot,
                view=view,
                component=what,
                decile=np.arange(1, 11),
                populations=len(a),
                studies=n.sum(axis=0),
                **curves,
            )
        )
        res.append(out)
    return pd.concat(res, ignore_index=True)


def run(a):
    conf = json.loads((a.root / "manifest.json").read_text())
    if confirm.describe(conf) != a.frozen:
        raise ValueError("different model or protocol")
    a.out.mkdir(exist_ok=True, parents=True)
    for family in a.families:
        f = read(a.root, family, a.frozen)
        z = tabulate(f)
        z.to_csv(a.out / (family + "_decile.csv"), index=False)
        f.to_csv(
            a.out / (family + "_decile_detail.csv.gz"),
            compression={"method": "gzip", "mtime": 0},
            index=False,
        )
        print(family, len(f), len(z), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--families", nargs="+", choices=["external", "chart"], default=["external", "chart"]
    )
    p.add_argument("--frozen", required=True)
    run(p.parse_args())
