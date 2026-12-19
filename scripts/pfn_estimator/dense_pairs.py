"""Projection of a known interaction onto the dense pair design's row space.

The Walsh products of independent fair bits are orthonormal in the population.
The best possible coefficients in the unweighted design's row space have
explained signal fraction equal to one diagonal entry of the projector.
This is a geometric diagnostic. No noisy responses or treatment labels enter.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from .analyze import write
from .assignment import structural_key
from .panels import structural


def fraction(x, i, j):
    if i == j:
        raise ValueError("two different columns required")
    z = 2.0 * x.astype(float) - 1.0
    gram = z @ z.T
    gram = (gram**2 - (z**2) @ (z**2).T) / 2
    pair = z[:, i] * z[:, j]
    return float(pair @ solve(gram, pair, assume_a="pos"))


def run(path):
    rows = []
    for seed in range(976532, 976544):
        _, (x, t, *_) = next(structural(seed))
        n, p = len(t), x.shape[1]
        i, j = sorted(structural_key(seed))
        rows.append(
            {
                "seed": seed,
                "n": n,
                "p": p,
                "fraction": fraction(x[:n], i, j),
                "expected_bound": 2 * n / (p * (p - 1)),
            }
        )
    write(path, rows)
    print(
        "Fraction of signal accessible to dense ridge on all pairs",
        np.quantile([r["fraction"] for r in rows], [0, 0.5, 1]),
        "mean",
        np.mean([r["fraction"] for r in rows]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    run(p.parse_args().csv)
