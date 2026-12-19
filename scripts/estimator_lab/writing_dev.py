"""Conditions for identifying a hidden measurement under varied wording."""

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.clauses import clauses
from oci.estimator_lab.phrase_groups import PhraseGroups, indicators, vocabulary
from oci.estimator_lab.shared_language import conditioned

from .oblique import simulate
from .prose_dev import Cached, diagnostic


def run(a):
    out = []
    start = time.monotonic()
    text = Cached(a.model)
    for i in a.indices:
        sample = simulate(i, style=a.style)
        n = len(sample.context)
        rows = [clauses(v) for v in sample.context + sample.usual + sample.changed]
        words = vocabulary(rows[:n])
        z = text(words)
        x = indicators(rows[:n], words)
        for level, method in itertools.product(a.levels, a.methods):
            m, controls = conditioned(x, level=level, estimator=method)
            features = PhraseGroups(words, m, z, text).project(rows)
            result = list(diagnostic(sample, [(method, features)]))
            for v in result:
                out.append(dict(i=i, controls=controls, level=level, **v))
            print(
                i,
                level,
                method,
                controls,
                *np.round([v["measured"] for v in result], 3),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    pd.DataFrame(out).to_csv(a.out, mode="x", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int)
    p.add_argument("--style", type=float)
    p.add_argument("--methods", nargs="+", default=["linear", "categorical"])
    p.add_argument("--levels", nargs="+", type=float, default=[0, 0.5, 1.0])
    p.add_argument("--model", type=Path, default=Path("lab/prose/small.npz"))
    run(p.parse_args())
