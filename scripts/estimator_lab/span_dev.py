"""Evaluate unlabeled recurring fragments in varying sentence surrounds."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.clauses import clauses
from oci.estimator_lab.phrase_groups import PhraseGroups, vocabulary
from oci.estimator_lab.spans import Fragments

from .incidental import variation
from .oblique import simulate
from .prose_dev import diagnostic


def run(a):
    start = time.monotonic()
    out = []
    for i in a.indices:
        rec = simulate(i, a.n)
        items = [clauses(q) for q in rec.context + rec.usual + rec.changed]
        rows = variation(items, i)
        n = a.n
        observed = len(vocabulary(rows[:n]))
        dictionary = Fragments.fit(rows[:n], coherent=not a.length_only)
        compressed = dictionary.project(rows)
        values = []
        for tag, keep in (("all", False), ("alternatives", True)):
            fit = PhraseGroups.learn(compressed[:n], restrict=keep)
            features = fit.project(compressed) if fit else np.zeros((len(rows), 0))
            values.append((tag, features))
        result = list(diagnostic(rec, values))
        for row in result:
            out.append(dict(i=i, n=n, observed=observed, eligible=len(dictionary.rates), **row))
        print(
            i,
            observed,
            len(dictionary.rates),
            np.round([r["measured"] for r in result], 3),
            round(time.monotonic() - start, 1),
            flush=True,
        )
    pd.DataFrame(out).to_csv(a.out, index=False, mode="x")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int)
    p.add_argument("--n", type=int, default=4096)
    p.add_argument("--length-only", action="store_true")
    run(p.parse_args())
