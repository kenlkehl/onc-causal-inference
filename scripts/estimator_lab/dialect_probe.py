"""Compare unsupervised statement contrasts by their development readout."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.dialect import Dialect
from oci.estimator_lab.meaning import polarity

from .coverage import diagnostic
from .language_shift import SELECTED
from .meaning_probe import data


def profile(a):
    for t in a.thresholds:
        for mix in a.mix:
            tag = f"d{a.width}_t{round(100 * t)}_m{round(100 * mix)}"
            if a.groups:
                yield (
                    tag.replace("d", "set", 1),
                    {"width": a.width, "threshold": t, "fraction": mix, "strength": a.strength},
                )
            else:
                yield tag, {"width": a.width, "threshold": t, "mix": mix}


def run(a):
    a.out.mkdir(exist_ok=False, parents=True)
    start = time.monotonic()
    from oci.estimator_lab.group_words import StatementGroups

    method = StatementGroups if a.groups else Dialect
    cue_file = "polarity2.npy" if a.expanded else "polarity.npy"
    cues = tuple(
        v.astype(np.float32) for v in polarity(np.load(a.source / cue_file), expanded=a.expanded)
    )
    n = 4096
    scores = []
    for key in SELECTED:
        (a.out / key).mkdir()
        for style in a.styles:
            x, z, k, quality, rows = data(a.source, key, style)
            if x[:n, k:].nnz or len(rows) != x.shape[0]:
                raise ValueError("unrecognized orders")
            features = {}
            for tag, kwargs in profile(a):
                fit = method.fit(x[:n, :k], z[:k], quality[:k], cues, **kwargs)
                features[tag] = np.vstack(
                    [fit.transform(x[:n, :k], z[:k]), fit.transform(x[n:], z)]
                ).astype(np.float32)
            np.savez_compressed(a.out / key / (style + ".npz"), rows=rows, **features)
            truth = np.load(a.root / "train" / "documented.fp64.npy", mmap_mode="r")[rows, 70:]
            for tag, u in features.items():
                diag = diagnostic(u, np.arange(n), np.arange(n, len(rows)), truth)
                for j, (r2, corr) in enumerate(diag.T):
                    scores.append(
                        {"key": key, "style": style, "tag": tag, "j": j, "r2": r2, "corr": corr}
                    )
            print(key, style, round(time.monotonic() - start, 1), flush=True)
            table = pd.DataFrame(scores)
            table.to_csv(a.out / "scores.csv", index=False)
    print(table.groupby(["style", "tag"])[["r2", "corr"]].mean().round(3))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=Path("lab/clauses"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--width", type=int, default=24)
    p.add_argument("--mix", type=float, nargs="+", default=[0.0, 0.4, 1.0])
    p.add_argument("--thresholds", type=float, nargs="+", default=[0.26, 0.36])
    p.add_argument("--styles", nargs="+", default=["new_site", "varied", "single"])
    p.add_argument("--groups", action="store_true")
    p.add_argument("--expanded", action="store_true")
    p.add_argument("--strength", type=float, default=4.0)
    run(p.parse_args())
