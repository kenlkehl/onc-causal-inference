"""Train measurements from continuous sentence vectors alone."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.clauses import clauses
from oci.estimator_lab.phrase_groups import indicators, vocabulary
from oci.estimator_lab.sentence_spectrum import Spectrum

from .incidental import variation
from .oblique import simulate
from .prose_dev import Cached, diagnostic


def panel(i, cache, *, vary=False, n=4096, style=None):
    group = simulate(i, n=n, style=style)
    rows = [clauses(r) for r in group.context + group.usual + group.changed]
    if vary:
        rows = variation(rows, i)
    terms = sorted(set().union(*rows))
    x = indicators(rows, terms)
    z = cache(terms)
    count = len(vocabulary(rows[:n]))
    return group, x, z, count


def run(a):
    start = time.monotonic()
    out = []
    cache = Cached(a.cache)
    for i in a.indices:
        sample, x, z, count = panel(i, cache, vary=a.vary, n=a.n, style=a.style)
        for reg in a.grid:
            model = Spectrum.fit(x[: a.n], z, regularization=reg, limit=a.limit, margin=a.margin)
            u = model.project(x, z)
            measures = list(diagnostic(sample, [("z", u), ("soft", np.tanh(u))]))
            for d in measures:
                out.append(dict(i=i, reg=reg, cutoff=model.control, above=count, **d))
            print(
                i,
                reg,
                x.shape[1],
                count,
                len(model.selected),
                round(model.control, 3),
                np.round([d["measured"] for d in measures], 3),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    pd.DataFrame(out).to_csv(a.out, index=False, mode="x")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--n", type=int, default=4096)
    p.add_argument("--style", type=float)
    p.add_argument("--vary", action="store_true")
    p.add_argument("--limit", type=int, default=32)
    p.add_argument("--margin", type=float, default=1.06)
    p.add_argument("--grid", type=float, nargs="+", default=[0.5])
    run(p.parse_args())
