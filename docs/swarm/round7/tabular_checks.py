#!/usr/bin/env python3
"""Cross-fit isolation, sign checks and a fixed representation ablation."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from tabular import NV, OPTIONS, N, Sample, nuisance, run, sample

from docs.swarm.round7.tabular_models import _basis, _predict


def check_crossfit():
    d = sample("sparse", 4200, 0)
    fold = np.arange(N) % 3
    hold = fold == 1
    x, v, y, a = d.x[:N], d.x[N : N + 12], d.y[:N], d.a[:N]
    initial = nuisance(x, v, a, y, False, fold)[0]
    changed_a, changed_y = a.copy(), y.copy()
    changed_a[hold] = 1 - a[hold]
    changed_y[hold] = 9.0 - 2 * y[hold]
    changed = nuisance(x, v, changed_a, changed_y, False, fold)[0]
    for method in OPTIONS:
        np.testing.assert_array_equal(
            initial[method][:N][hold], changed[method][:N][hold]
        )
    print(
        "Changing all held assignments and outcomes left their nested predictions exactly equal"
    )


def check_symmetry():
    # Repeat the whole synthetic diagnostic, including the baseline library.
    for case, draw in (("sparse", 4201), ("binary_effect", 4202)):
        d = sample(case, draw, 200)
        observed = run(d, draw)
        shift = float(d.binary)
        for kind, transformed in (
            (
                "reverse assignment",
                Sample(d.x, 1 - d.a, d.y, d.binary, 1 - d.e, d.mu1, d.mu0),
            ),
            (
                "reverse outcome",
                Sample(
                    d.x, d.a, shift - d.y, d.binary, d.e, shift - d.mu0, shift - d.mu1
                ),
            ),
        ):
            altered = run(transformed, draw)
            for method in OPTIONS:
                before, after = observed[method], altered[method]
                errors = [abs(before["aipw"] + after["aipw"])]
                for metric in ("qrmse", "mrmse", "raw", "alpha", "gated"):
                    errors.append(abs(before[metric] - after[metric]))
                print(case, kind, method, "maximum deviation", max(errors), flush=True)


def ablation(case, draw):
    # Every ablation input is complete and has no constant training column.
    # The only difference is removal of the median splits and their products.
    d = sample(case, draw, 200)
    xv = d.x[: N + NV]
    p = xv.shape[1]
    assert np.isfinite(xv).all() and np.all(xv[:N].std(axis=0) > 0)
    z = _basis(xv, N)
    n0 = d.a[:N] < 0.5
    for label, x in (("linear_products", z[:, :p]), ("with_splits", z)):
        (q,) = _predict(x, d.a[:N], (np.ones(N, dtype=bool),), True)
        m0, m1 = _predict(x, d.y[:N], (n0, ~n0), d.binary)
        val = slice(N, N + NV)
        e = d.e[val]
        truth = (1 - e) * d.mu0[val] + e * d.mu1[val]
        marginal = (1 - q) * m0 + q * m1
        yield {
            "case": case,
            "draw": draw,
            "method": label,
            "qrmse": np.mean((q - e) ** 2) ** 0.5,
            "mrmse": np.mean((marginal - truth) ** 2) ** 0.5,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    check_crossfit()
    check_symmetry()
    cases = (
        "smooth_null",
        "off_center_null",
        "sparse",
        "dense_assignment",
        "binary_null",
        "three_way_null",
        "public_aligned",
    )
    methods = ("linear_products", "with_splits")
    with args.out.open("x", newline="") as f:
        writer = None
        for case in cases:
            records = []
            for draw in range(4300, 4332):
                for row in ablation(case, draw):
                    records.append(row)
                    if writer is None:
                        writer = csv.DictWriter(f, list(row), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
            f.flush()
            for key in ("qrmse", "mrmse"):
                values = np.array(
                    [[r[key] for r in records if r["method"] == m] for m in methods]
                )
                diff = values[1] - values[0]
                print(
                    case,
                    key,
                    *values.mean(axis=1),
                    "paired SE",
                    diff.std(ddof=1) / np.sqrt(len(diff)),
                    flush=True,
                )


if __name__ == "__main__":
    main()
