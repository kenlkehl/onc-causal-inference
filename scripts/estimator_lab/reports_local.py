"""Development diagnostics on the vocabulary fitted within a long history."""

import argparse
import time
from pathlib import Path

import numpy as np

from oci.estimator_lab.incidence import categorical_groups
from oci.estimator_lab.shared_language import conditioned

from .mixed_inputs import N
from .oblique import simulate
from .prose_dev import diagnostic


def observed(i, root, width=1536):
    with np.load(root / f"input_{i}.npz", allow_pickle=False) as f:
        x = f["x"]
        p = x[:N].mean(0)
        use = np.flatnonzero((p >= 0.02) & (p <= 0.98))[:width]
        return x[:, use].astype(float), f["words"][use]


def compare(x, minimum):
    g = categorical_groups(x[:N])
    sizes = g.sum(0)[g.argmax(1)]
    for k in minimum:
        use = sizes >= k
        m, d = conditioned(x[:N, use], estimator="pool")
        yield f"k{k}_{use.sum()}_{d}", m.transform(x[:, use])


def run(a):
    start = time.monotonic()
    for i in a.indices:
        x, _terms = observed(i, a.root, a.width)
        sample = simulate(i)
        for v in diagnostic(sample, compare(x, a.minimum)):
            if v["version"] == "usual":
                print(
                    i,
                    v["method"],
                    v["p"],
                    round(v["measured"], 4),
                    round(v["latent"], 4),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--minimum", type=int, nargs="+", default=[2, 3, 1])
    p.add_argument("--root", type=Path, default=Path("lab/report_inventory"))
    p.add_argument("--width", type=int, default=1536)
    run(p.parse_args())
