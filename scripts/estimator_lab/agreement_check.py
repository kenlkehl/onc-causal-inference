"""Development-only evaluation of topic and agreement mechanisms."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.agreement import Agreement
from oci.estimator_lab.meaning import polarity

from .coverage import diagnostic
from .language_shift import SELECTED
from .meaning_probe import data

PROFILES = {
    "base": (0.0, 0, 0.0, False),
    "smooth": (0.0, 2, 0.0, False),
    "wide": (0.5, 0, 0.0, True),
    "adapt": (0.35, 0, 0.75, True),
    "agree": (0.35, 2, 0.75, True),
    "center": (0.0, 0, 1.0, False),
    "diverse": (0.0, 0, 0.0, True),
}


def run(a):
    a.out.mkdir(exist_ok=False, parents=True)
    start = time.monotonic()
    cues = tuple(
        z.astype(np.float32)
        for z in polarity(
            np.load(a.source / ("polarity2.npy" if a.expanded else "polarity.npy")),
            expanded=a.expanded,
        )
    )
    n = 4096
    rows = []
    for key in SELECTED:
        (a.out / key).mkdir()
        for style in a.styles:
            x, z, k, quality, ids = data(a.source, key, style)
            if x[:n, k:].nnz or x.shape[0] != len(ids):
                raise ValueError("unexpected overlap")
            values = {}
            for rule in a.rules:
                for threshold in a.thresholds:
                    r, j, b, d = PROFILES[rule]
                    model = Agreement.fit(
                        x[:n, :k],
                        z[:k],
                        quality[:k],
                        cues,
                        width=a.width,
                        t=threshold,
                        refine=r,
                        iteration=j,
                        center_score=b,
                        diverse=d,
                    )
                    feats = np.vstack(
                        [model.transform(x[:n, :k], z[:0]), model.transform(x[n:], z[k:])]
                    )
                    tag = f"{rule}_{a.width}_{round(100 * threshold)}"
                    values[tag] = feats.astype(np.float32)
            np.savez_compressed(a.out / key / (style + ".npz"), rows=ids, **values)
            truth = np.load(a.root / "train" / "documented.fp64.npy", mmap_mode="r")[ids, 70:]
            for tag, feats in values.items():
                sc = diagnostic(feats, np.arange(n), np.arange(n, len(ids)), truth)
                rows.append(
                    {
                        "key": key,
                        "style": style,
                        "tag": tag,
                        "r2": sc[0].mean(),
                        "corr": sc[1].mean(),
                    }
                )
            print(key, style, len(values), round(time.monotonic() - start, 2), flush=True)
            pd.DataFrame(rows).to_csv(a.out / "all.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=Path("lab/clauses"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--width", type=int, default=24)
    p.add_argument("--rules", nargs="+", default=list(PROFILES))
    p.add_argument("--thresholds", nargs="+", type=float, default=[0.34, 0.42])
    p.add_argument("--styles", nargs="+", default=["new_site", "single", "varied"])
    p.add_argument("--expanded", action="store_true")
    run(p.parse_args())
