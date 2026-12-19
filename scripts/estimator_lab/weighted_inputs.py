"""Build the frequency-weighted measurement features without studying outcomes."""

import argparse
import time
from pathlib import Path

import numpy as np

from oci.estimator_lab.enrichment import fit
from oci.estimator_lab.phrases import Background

from .history import DEVELOP


def run(a):
    start = time.monotonic()
    a.out.mkdir(exist_ok=True, parents=True)
    bg = None if a.context_only else Background.load(a.background)
    for i in a.indices:
        path = a.out / (DEVELOP[i] + ".npz")
        if path.exists():
            raise FileExistsError(path)
        features = {}
        for label in ("combined", "ordinary"):
            with np.load(a.source / (DEVELOP[i] + "_" + label + ".npz"), allow_pickle=False) as f:
                if bg is not None and (
                    not np.array_equal(bg.count[f["keys"]], f["ref"]) or int(f["size"]) != bg.size
                ):
                    raise ValueError("reference frequencies changed")
                if "rows" in features and not np.array_equal(features["rows"], f["rows"]):
                    raise ValueError("inconsistent cohort")
                features["rows"] = f["rows"]
                x = f["x"]
                q = f["q"]
                if a.context_only:
                    from oci.estimator_lab.inventory import coordinates

                    x = x[:, :2048]
                    q = q[:, :2048]
                    model = coordinates(x)
                else:
                    model = fit(x, (f["ref"] + 1.0) / (bg.size + 2.0))
                features[label] = np.vstack([model.transform(x), model.transform(q)])
                print(
                    i, label, features[label].shape, round(time.monotonic() - start, 2), flush=True
                )
        tmp = path.with_suffix(".tmp")
        with tmp.open("xb") as f:
            np.savez_compressed(f, **features)
        tmp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("indices", nargs="+", type=int, choices=range(len(DEVELOP)))
    p.add_argument("--source", type=Path, default=Path("lab/enrichment"))
    p.add_argument("--background", type=Path, default=Path("lab/local/base.npz"))
    p.add_argument("--out", type=Path, default=Path("lab/weighted"))
    p.add_argument("--context-only", action="store_true")
    run(p.parse_args())
