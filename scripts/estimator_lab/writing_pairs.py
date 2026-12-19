"""Test the intervention on author style in matched patient records."""

import argparse
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.clauses import clauses
from oci.estimator_lab.phrase_groups import PhraseGroups

from .oblique import simulate
from .prose_dev import Cached, diagnostic


def fits(rec, encoders, origin=True, link=False):
    all_notes = rec.context + rec.usual + rec.changed
    rows = [clauses(doc) for doc in all_notes]
    n = len(rec.context)
    if origin:
        base = PhraseGroups.learn(rows[:n], adjust=False)
        yield "raw", base.project(rows) if base else np.zeros((len(rows), 0))
    m = PhraseGroups.learn(rows[:n], adjust=True)
    if m is None:
        yield "reports", np.zeros((len(rows), 0))
        for name, _ in encoders:
            yield name, np.zeros((len(rows), 0))
        return
    yield "reports", m.project(rows)
    for name, cache in encoders:
        if link:
            fit = PhraseGroups.learn(rows[:n], encoder=cache, link=True)
        else:
            fit = replace(m, encoder=cache, vectors=cache(m.terms))
        yield name, fit.project(rows)


def run(a):
    start = time.monotonic()
    encoders = [(s, Cached(a.text / (s + ".npz"))) for s in a.models]
    out = []
    for i in a.indices:
        check = None
        for style in a.styles:
            x = simulate(i, a.n, style=style)
            if check is not None and not np.array_equal(check, x.estimate):
                raise ValueError("unmatched patients")
            check = x.estimate
            data = list(diagnostic(x, fits(x, encoders, origin=not a.only, link=a.link)))
            for row in data:
                out.append(dict(n=a.n, i=i, style=style, **row))
            print(
                i,
                style,
                np.round([r["measured"] for r in data], 3),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    pd.DataFrame(out).to_csv(a.out, mode="x", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--n", type=int, default=4096)
    p.add_argument("--text", type=Path, default=Path("lab/prose"))
    p.add_argument("--models", nargs="*", default=["small", "large"])
    p.add_argument("--only", action="store_true")
    p.add_argument("--link", action="store_true")
    p.add_argument("--styles", nargs="+", type=float, default=[0.5, 0.88, 1.0])
    run(p.parse_args())
