"""Stress just the supplemental empirical screen. No study or encoder fits."""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd().resolve()))
from oci.swarm_pipeline.unified_v3 import _empty_pair_warnings, _MaterialPairs


def example(n: int, seed: int):
    """Balanced two-factor table, plus 38 unrelated binary measurements."""
    rng = np.random.default_rng(np.random.SeedSequence([817516, n, seed]))
    x = rng.integers(0, 2, (n, 40), dtype=np.int8)
    x[:, 0] = np.arange(n) % 2
    x[:, 1] = (np.arange(n) // 2) % 2
    flips = rng.random(n)
    return x, flips


def draw(n, seed, p):
    x, u = example(n, seed)
    a = x[:, 0] ^ x[:, 1] ^ (u < p)
    d = _MaterialPairs()
    q, stat = _empty_pair_warnings(x, x[:4], a, 4, material=d)
    if stat["tested_cells"] != 4 * math.comb(40, 2):
        raise AssertionError("Incomplete pair family")
    return bool(d.count), int(q.sum())


def rows(trials):
    for n in (512, 1200):
        for p in (0.0, 0.02, 0.05, 0.1, 0.5):
            m = n // 4
            # The four disjoint groups have independent treatment draws.
            # Count either direction in which a group can be single-arm.
            any_pure = -math.expm1(4 * math.log1p(-((1 - p) ** m + p**m))) if p else 1.0
            results = [draw(n, i, p) for i in range(trials)]
            yield {
                "n": n,
                "minority_probability": p,
                "replications": trials,
                "any_material_pair": sum(x for x, _ in results),
                "queries_warned_out_of_4_per_draw": sum(y for _, y in results),
                "chance_any_of_four_cells_single_arm": any_pure,
            }


if __name__ == "__main__":
    data = list(rows(200))
    dest = csv.DictWriter(sys.stdout, fieldnames=data[0].keys(), lineterminator="\n")
    dest.writeheader()
    dest.writerows(data)
