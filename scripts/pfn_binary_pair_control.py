"""Check the theory report's narrow binary interaction test on the pilot controls.

Each feature is an independent fair bit before assignment and each query has
the same distribution as a context patient. This test is a diagnostic for
that restricted family. Prognostic interactions or correlated adjustment
variables can produce false positives. There is no general causal guarantee.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import binom

from scripts.evaluate_pfn_v5_pilot import controls


def scan(x, t, y, alpha=0.01):
    """Choose a pair and sign using treated rows only, or return no pair."""
    p = x.shape[1]
    treated = t.astype(bool)
    z = 2.0 * x[treated].astype(np.float32) - 1.0
    outcome = 2.0 * y[treated].astype(np.float32) - 1.0
    products = z.T @ (z * outcome[:, None])
    i, j = np.triu_indices(p, 1)
    k = np.abs(products[i, j]).argmax()
    score = products[i[k], j[k]]
    agreements = int((len(z) + abs(score)) / 2)
    prob = 2 * len(i) * binom.sf(agreements - 1, len(z), 0.5)
    if prob > alpha:
        return None
    return i[k], j[k], int(np.sign(score))


def check(blocks=12):
    for seed in range(711056, 711056 + blocks):
        for meta, (x, t, y, _, _, effect, _) in controls(seed):
            if meta["ot"] != "binary":
                continue
            fitted = scan(x[: len(t)], t, y)
            if fitted is None:
                pattern = np.zeros(len(effect))
            else:
                i, j, sign = fitted
                pattern = sign * (2 * x[len(t) :, i] - 1) * (2 * x[len(t) :, j] - 1)
            # True magnitude used only for scoring, never for selection.
            # Compare the sign pattern on all 128 balanced queries.
            yield {
                **meta,
                "selected": int(fitted is not None),
                "matches": int(np.array_equal(pattern, np.sign(effect))),
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    rows = list(check())
    with parser.parse_args().csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
