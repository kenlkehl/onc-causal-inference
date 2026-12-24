"""Sensitivity and false warnings from the supplemental pair screen in isolation."""

import argparse
import csv
from pathlib import Path

import numpy as np

from oci.swarm_pipeline.unified_v3 import _empty_pair_warnings


def rows(draws=250):
    # One query per cell. Two opposing cells range from deterministic assignment
    # to complete overlap. The other 40 cells always have fair allocation.
    q = np.indices((6, 7)).reshape(2, -1).T.astype(float)
    for size in (10, 24, 64):
        x = np.repeat(q, size, axis=0)
        for minority in (0.0, 0.05, 0.20, 0.50):
            p = np.full(len(q), 0.5)
            p[0], p[-1] = minority, 1 - minority
            rng = np.random.default_rng([52349, size])
            flags = np.zeros((draws, len(q)), dtype=bool)
            for i in range(draws):
                a = (rng.random(len(x)) < np.repeat(p, size)).astype(np.int8)
                flags[i], _ = _empty_pair_warnings(x, q, a, len(q))
            yield {
                "observations_per_cell": size,
                "minority_probability": minority,
                "draws": draws,
                "target_cells_warned": flags[:, [0, -1]].sum(),
                "target_warning_rate": flags[:, [0, -1]].mean(),
                "background_cells_warned": flags[:, 1:-1].sum(),
                "background_warning_rate": flags[:, 1:-1].mean(),
                "studies_with_any_warning": flags.any(axis=1).sum(),
            }


def main(dest):
    results = list(rows())
    with dest.open("x", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=results[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    main(parser.parse_args().dest)
