"""Falsify the novelty assumption while holding patient information fixed.

Construct reference *frequencies* for an unrelated population with the
same alphabet but no common mapping of indicators to traits. Leave the
candidate pool fixed. This tests one step, conditional on having already
found the terms; vocabulary discovery itself can fail sooner.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.enrichment import fit
from oci.estimator_lab.phrases import Reader, presence

from .hints import alignment, histories
from .history import DEVELOP
from .mixed_inputs import N, added


def compare(x, q, bg, external, method=fit, levels=(0.0, 0.02, 0.10, 0.50, 1.0)):
    for share in levels:
        # Union of the original documentation and an independent additional
        # observation, seen in the specified fraction of background histories.
        p = bg + (1.0 - bg) * share * external
        if (p >= 1.0).any():
            raise ValueError("invalid reference rates")
        model = method(x, p)
        yield share, np.vstack([model.transform(x), model.transform(q)])


def source_data(i, source):
    # A *different* topic assignment, prevalence and clue strength. No
    # diagnostic targets are involved in the reference or fitting code.
    reference = histories(
        158917 + i, 4096, strength=0.53, q=0, themes=10, clues=9, width=320, ragged=True
    )
    scan = Reader()
    with np.load(source / (DEVELOP[i] + "_combined.npz")) as data:
        background = (data["ref"] + 1.0) / (data["size"] + 2.0)
        external = presence(data["keys"], [scan(h)[0] for h in reference.notes]).mean(0)
        return data["x"], data["q"], background, external


def stats(i, method, groups):
    r = added(i)
    for label, values in groups:
        yield {
            "i": i,
            "method": method,
            "variation": label,
            "width": values.shape[1],
            "latent": np.mean(alignment(r.truth, values, N) ** 2),
            "optimal": np.mean(alignment(r.mean, values, N) ** 2),
        }


def run(a):
    start = time.monotonic()
    out = []
    for i in a.indices:
        x, q, bg, external = source_data(i, a.source)
        for row in stats(i, "weighted", compare(x, q, bg, external)):
            print(
                i,
                row["variation"],
                round(row["optimal"], 3),
                round(time.monotonic() - start, 2),
                flush=True,
            )
            out.append(row)
    pd.DataFrame(out).to_csv(a.out, index=False, mode="x")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int, choices=range(len(DEVELOP)))
    p.add_argument("--source", type=Path, default=Path("lab/enrichment"))
    run(p.parse_args())
