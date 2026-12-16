"""Measure day-180 benefit on the same patients at four follow-up cutoffs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from oci.tabular_pfn.survival_curve import ENDS
from scripts.predict_survival_curves import load_curve_model
from scripts.prepare_survival_curves import digest, set_device
from scripts.survival_curve_challenges import CUTOFFS, PANELS, cases


def check(model, n=PANELS["timing"]):
    """Each row fixes treatment, baseline, outcome law and random shocks."""
    pred = np.empty((n, len(CUTOFFS), 2))
    truth = []
    for i in range(n):
        group = {
            c.meta["cutoff"]: c
            for c in cases("timing", i)
            if c.meta["pattern"] == "equal_year_one"
        }
        first = group[180]
        truth.append(np.diff(first.means[..., ENDS.index(180)], axis=1).mean())
        for j, cutoff in enumerate(CUTOFFS):
            c = group[cutoff]
            np.testing.assert_array_equal(c.data.treatment, first.data.treatment)
            np.testing.assert_array_equal(c.data.x, first.data.x)
            np.testing.assert_array_equal(np.minimum(c.data.days, 180), first.data.days)
            np.testing.assert_array_equal(
                c.data.event * (c.data.days <= 180), first.data.event
            )
            np.testing.assert_array_equal(c.means, first.means)
            result = model.predict_curve(c.data, [180])
            pred[i, j] = result.days_gained[:, 0].cpu().numpy()
    if not np.isfinite(pred).all() or not np.all(np.array(truth) < 0):
        raise ValueError("Expected finite predictions and early harm")
    return pred, np.array(truth)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--allow-historical", action="store_true")
    args = parser.parse_args()
    set_device(args.device, 0.12)
    predictions, hashes = [], []
    for path in args.checkpoints:
        model = load_curve_model(path, args.device, allow_historical=args.allow_historical)
        pred, truth = check(model)
        predictions.append(pred)
        hashes.append(digest(path))
        del model
    if len(set(hashes)) != len(hashes):
        parser.error("Provide each fit only once")
    values = np.stack(predictions)
    means = values.mean(-1)
    output = {
        "sha256": hashes,
        "studies": len(truth),
        "fits": len(hashes),
        "effect_days": float(truth.mean()),
        "cutoffs": {
            str(day): {
                "mean_days": float(means[:, :, j].mean()),
                "early_harm_count": int((means[:, :, j] < 0).sum()),
                "max_profile_change_days": float(abs(values[:, :, j] - values[:, :, 0]).max()),
            }
            for j, day in enumerate(CUTOFFS)
        },
    }
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
