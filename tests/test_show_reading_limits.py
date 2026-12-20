"""Display checks use invented aggregate values, independent of the calculator."""

import csv
import math
from itertools import product

import pytest

from scripts.estimator_lab.evidence_browser import reading_limits
from scripts.estimator_lab.sign_efficiency import optimal


def demonstration(root, error=None):
    bucket = root / "sign_value"
    bucket.mkdir()
    bounds, flags = [], []
    for n, p, k, scale, q in product(
        (4096, 20000),
        (32, 500),
        (1, 2, 3),
        (0.025, 0.05, 0.1),
        (0.0, 0.025, 0.05, 0.1, 0.15),
    ):
        rho = (1 - 2 * q) ** k
        row = {"n": n, "p": p, "degree": k, "strength": scale, "error": q}
        bounds.append(
            dict(
                row,
                candidates=math.comb(p, k),
                retained=rho**2,
                lower=rho**2 / 3,
                upper=rho**2 / 2,
                fixed=rho**2 / 4,
            )
        )
        if p == 500 and scale == 0.05:
            flags.append(dict(row, retained=rho, fixed=rho / 4))
    if error:
        error(bounds, flags)
    for name, series in (("bounds", bounds), ("flagged", flags)):
        with (bucket / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, list(series[0]))
            writer.writeheader()
            writer.writerows(reversed(series))


def test_matched_reading_comparisons(tmp_path):
    demonstration(tmp_path)
    out = reading_limits(tmp_path)
    assert len(out) == 36
    assert sum("flagged" in row for group in out.values() for row in group) == 30
    row = out["20000_500_3_0.05"][2]
    assert row["candidates"] == 20708500
    assert row["error"] == 0.05
    assert row["flagged"] == pytest.approx(0.9**3 / 4)
    assert row["fixed"] == pytest.approx(0.9**6 / 4)


@pytest.mark.parametrize(
    "error",
    [
        lambda b, f: b.pop(),
        lambda b, f: f.pop(),
        lambda b, f: f.append(f[0]),
        lambda b, f: f[0].update(n=30),
        lambda b, f: b[0].update(upper=0.2),
        lambda b, f: b[0].update(fixed=0.7),
        lambda b, f: b[0].update(lower=float("nan")),
        lambda b, f: f[0].update(fixed=0.1),
        lambda b, f: f[-1].update(retained=1.0),
        lambda b, f: b[-1].update(candidates=3),
    ],
)
def test_inconsistent_grid_is_rejected(tmp_path, error):
    demonstration(tmp_path, error)
    with pytest.raises(ValueError):
        reading_limits(tmp_path)


@pytest.mark.parametrize(
    "args", [(0, 100, 0.1), (4, 0, 0.1), (4, 1.1, 0.1), (4, 20, 1.0), (4, 20, -0.01)]
)
def test_invalid_design(args):
    with pytest.raises(ValueError):
        optimal(*args)
