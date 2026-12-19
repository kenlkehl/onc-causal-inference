"""Generate a self-contained, browser-readable calculation, without patient data."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np


def key(row):
    return tuple(
        int(float(row[name]) * scale + 0.5)
        for name, scale in zip(
            ["p", "n", "order", "delta", "error"], [1, 1, 1, 100, 100], strict=True
        )
    )


def panels(optimal, specific):
    with optimal.open() as f:
        rows = [row for row in csv.DictReader(f) if row["order"] != "mixture"]
    with specific.open() as f:
        joint = list(csv.DictReader(f))
    controls = {key(r): r for r in rows}
    predictor = {key(r): r for r in joint}
    grid = set(
        product([64, 500], [1280, 4096, 10000, 20000], [1, 2, 3], [3, 5, 8, 12, 16], [0, 5, 10])
    )
    if (
        len(rows) != len(grid)
        or len(joint) != len(grid)
        or set(controls) != grid
        or set(predictor) != grid
    ):
        raise ValueError("expected all settings once")
    out = {}
    for spec in sorted(grid):
        c, p = controls[spec], predictor[spec]
        lo, hi, ideal = [float(c[k]) for k in ("lower", "upper", "measurement")]
        np.testing.assert_allclose(
            [lo, hi], [float(p[k]) for k in ("optimal_low", "optimal_high")], rtol=0, atol=1e-9
        )
        a, b = [float(p[k]) for k in ("low", "high")]
        if not (0 <= lo <= hi <= ideal <= 1 and np.isfinite(a) and a <= b <= hi + 1.0e-8):
            raise ValueError("inconsistent gain bounds")
        out[".".join(map(str, spec))] = [round(i * 100, 9) for i in (ideal, lo, hi, a, b)]
    return out


def write(optimal, specific, out):
    values = panels(optimal, specific)
    template = Path(__file__).with_suffix(".html").read_text()
    if template.count("DATA_HERE") != 1:
        raise ValueError("incorrect template")
    out.write_text(
        template.replace("DATA_HERE", json.dumps(values, separators=(",", ":"), allow_nan=False))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for x in ["optimal", "specific", "out"]:
        p.add_argument(x, type=Path)
    a = p.parse_args()
    write(a.optimal, a.specific, a.out)
