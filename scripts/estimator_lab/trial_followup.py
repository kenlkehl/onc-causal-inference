"""Hold trial people, assignment, predictions and events fixed. Change only censoring."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab import network

from . import followup, trial_check
from .confirm_models import digest


def cases(i, model, n=4096):
    pred = None
    train = np.arange(n)
    held = n + train
    for example, both, _ in followup.design(i, n=2 * n, q=1, both_means=True):
        s = example.study
        if pred is None:
            if example.labels["law"] != "none":
                raise ValueError("training requires complete follow-up")
            context = s.split(train, held)
            ans = network.predict(context, model)
            pred = np.column_stack([ans["mu0"], ans["mu1"]])
            assigned = s.a[held]
        np.testing.assert_array_equal(assigned, s.a[held])
        np.testing.assert_array_equal(context.query, s.x[held])
        report = trial_check.evaluate(
            pred,
            assigned,
            s.y[held],
            np.full(n, 0.5),
            endpoint="rmst",
            horizon=s.unit,
            event=s.event[held],
            censoring_bounds=True,
        )
        # Only the evaluator has access to simulated conditional means.
        mean = both[held]
        tau = mean[:, 1] - mean[:, 0]
        effect = (pred[:, 1] - pred[:, 0]) / s.unit
        table = report["effect"]
        true_gain = float(np.mean((tau - effect.mean()) ** 2 - (tau - effect) ** 2))
        true = float(tau.mean())
        lo, hi = np.array(table["mean"]["completion"]) / s.unit
        lower, upper = np.array(table["mean"]["simultaneous95"]) / s.unit
        gain_lo, gain_hi = np.array(table["gain_over_constant"]["completion"]) / s.unit**2
        low, high = np.array(table["gain_over_constant"]["simultaneous95"]) / s.unit**2
        yield {
            "seed": i,
            "law": example.labels["law"],
            "incomplete": report["incomplete"] / n,
            "true": true,
            "estimated": effect.mean(),
            "lo": lo,
            "hi": hi,
            "length": hi - lo,
            "lower": lower,
            "upper": upper,
            "covered": lower <= true <= upper,
            "gain": true_gain,
            "gain_lo": gain_lo,
            "gain_hi": gain_hi,
            "positive": low > 0,
            "gain_covered": low <= true_gain <= high,
        }


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    version = digest(a.model)
    model = network.load(a.model)
    for i in range(a.first, a.count):
        path = a.out / f"{i:03d}.csv"
        if path.exists():
            if set(pd.read_csv(path).model) != {version}:
                raise ValueError("changed predictor")
            continue
        dt = pd.DataFrame(cases(i, model))
        dt["model"] = version
        temp = path.with_suffix(".tmp")
        dt.to_csv(temp, index=False)
        temp.replace(path)
        print(i, round(time.monotonic() - start, 1), flush=True)
    all_rows = pd.concat([pd.read_csv(a.out / f"{i:03d}.csv") for i in range(a.count)])
    if (
        len(all_rows) != 5 * a.count
        or all_rows.duplicated(["seed", "law"]).any()
        or set(all_rows.model) != {version}
    ):
        raise ValueError("incomplete trial comparison")
    print(all_rows.groupby("law").mean(numeric_only=True).round(6).T.to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--model", type=Path, default=Path("lab/release/regression.npz"))
    p.add_argument("--count", type=int, default=36)
    p.add_argument("--first", type=int, default=0)
    run(p.parse_args())
