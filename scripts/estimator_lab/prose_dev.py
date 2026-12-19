"""Estimate recovery, with no training labels, of indirect prose evidence."""

import argparse
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.clauses import clauses
from oci.estimator_lab.inventory import WordInventory
from oci.estimator_lab.phrase_groups import PhraseGroups

from .hints import alignment
from .oblique import simulate


class Cached:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            self.cache = dict(zip(f["text"], f["values"], strict=True))

    def __call__(self, texts):
        return np.asarray([self.cache[k] for k in texts])


def catalog(rec, encoders, options, adjust=False):
    all_notes = rec.context + rec.usual + rec.changed
    w = WordInventory.fit(rec.context)
    yield "words", w.transform(all_notes)
    rows = [clauses(doc) for doc in all_notes]
    c = PhraseGroups.learn(rows[: len(rec.context)], adjust=adjust)
    yield "phrases", c.project(rows)
    for name, cache in encoders:
        e = replace(c, encoder=cache, vectors=cache(c.terms))
        for scale, reject in options:
            yield (
                name + "_" + str(scale) + "_" + str(reject),
                e.project(rows, scale=scale, reject=reject),
            )


def diagnostic(rec, features):
    n = len(rec.context)
    q = len(rec.usual)
    y = rec.estimate
    for method, x in features:
        if not np.isfinite(x).all():
            raise ValueError("nonfinite measurements")
        for j, version in enumerate(["usual", "changed"]):
            a = np.vstack([x[:n], x[n + q * j : n + q * (j + 1)]])
            gain = alignment(y, a, n)
            hidden = alignment(rec.hidden, a, n)
            yield {
                "method": method,
                "p": x.shape[1],
                "version": version,
                "measured": np.mean(gain**2),
                "signed": np.mean(gain),
                "latent": np.mean(hidden**2),
                "ceiling": np.mean(y[n:].var(0) / (4 * rec.frequency * (1 - rec.frequency))),
            }


def run(a):
    encoders = [(s, Cached(a.text / (s + ".npz"))) for s in a.models]
    options = [(b, t) for b in a.scales for t in a.thresholds]
    start = time.monotonic()
    data = []
    for i in a.indices:
        rec = simulate(i, a.n)
        df = pd.DataFrame(diagnostic(rec, catalog(rec, encoders, options, adjust=a.adjust)))
        data.append(df.assign(i=i))
        print(
            i,
            df.groupby("version").measured.max().round(3).to_dict(),
            round(time.monotonic() - start, 1),
            flush=True,
        )
    pd.concat(data).to_csv(a.out, index=False, mode="x")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--n", type=int, default=4096)
    p.add_argument("--adjust", action="store_true")
    p.add_argument("--text", type=Path, default=Path("lab/prose"))
    p.add_argument("--models", nargs="*", default=["small", "large"])
    p.add_argument("--scales", nargs="+", type=float, default=[16.0])
    p.add_argument("--thresholds", nargs="+", type=float, default=[0.35])
    run(p.parse_args())
