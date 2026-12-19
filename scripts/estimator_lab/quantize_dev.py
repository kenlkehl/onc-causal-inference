"""Does learning a vocabulary in embedding space transfer to new writing?"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.quantize import Topics

from .prose_dev import Cached, diagnostic
from .spectrum_dev import panel


def run(a):
    start = time.monotonic()
    cache = Cached(a.cache)
    out = []
    for i in a.indices:
        group, x, z, n = panel(i, cache, vary=True, n=a.n, style=a.style)
        for t in a.grid:
            model = Topics.fit(x[: a.n], z, threshold=t)
            if model is None:
                raise ValueError("no eligible wordings")
            values = [(key, model.project(x, z, mode=key)) for key in a.modes]
            result = list(diagnostic(group, values))
            for row in result:
                out.append(
                    dict(
                        i=i,
                        above=n,
                        threshold=t,
                        centers=len(model.axes),
                        common=int(model.use.sum()),
                        **row,
                    )
                )
            print(
                i,
                t,
                n,
                len(model.axes),
                int(model.use.sum()),
                len(model.model.bias),
                np.round([r["measured"] for r in result], 3),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    pd.DataFrame(out).to_csv(a.out, index=False, mode="x")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int)
    p.add_argument("--n", type=int, default=4096)
    p.add_argument("--style", type=float)
    p.add_argument("--grid", nargs="+", type=float, default=[0.56])
    p.add_argument("--modes", nargs="+", default=["hard", "auto"])
    run(p.parse_args())
