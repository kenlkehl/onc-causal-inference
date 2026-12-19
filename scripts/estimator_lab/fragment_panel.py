"""Unsupervised phrase discovery in vignette sentences with variable surrounds.

A context fit can be cached without its simulator and without labels.
A vocabulary cache stores isolated frozen sentence embeddings only.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.clauses import clauses
from oci.estimator_lab.language import SentenceEncoder
from oci.estimator_lab.phrase_groups import PhraseGroups, vocabulary
from oci.estimator_lab.spans import Reader

from .incidental import variation
from .oblique import simulate
from .prose_dev import Cached, diagnostic


def source(i, n):
    rec = simulate(i, n)
    items = [clauses(q) for q in rec.context + rec.usual + rec.changed]
    return variation(items, i)


def read(root, i):
    with (root / f"words_{i}.json").open() as f:
        d = json.load(f)
    return set(d["allowed"]), [set(r) for r in d["rows"]], d["info"]


def run(a):
    start = time.monotonic()
    a.root.mkdir(exist_ok=True, parents=True)

    def elapsed():
        return round(time.monotonic() - start, 1)

    if a.encode:
        sentences = set()
        for i in a.indices:
            terms, rows, info = read(a.root, i)
            sentences.update(terms)
            for row in rows:
                sentences.update(row)
        words = sorted(sentences)
        print(len(words), elapsed(), flush=True)
        encoder = SentenceEncoder(a.encode, device=a.device, batch_size=64)
        vectors = encoder(words)
        with a.out.open("xb") as f:
            np.savez(f, text=words, values=vectors)
        print(vectors.shape, elapsed(), flush=True)
        return
    if not a.out:
        for i in a.indices:
            rows = source(i, a.n)
            reader = Reader.fit(rows[: a.n])
            kept = reader.project(rows, retain=True)
            info = {
                "i": i,
                "n": a.n,
                "common": len(vocabulary(rows[: a.n])),
                "prefix": len(reader.leading),
                "suffix": len(reader.trailing),
                "terms": len(reader.terms),
                "outside": len(set.union(*kept) - reader.terms),
            }
            print(info, elapsed(), flush=True)
            data = {
                "allowed": sorted(reader.terms),
                "rows": [sorted(r) for r in kept],
                "info": info,
            }
            with (a.root / f"words_{i}.json").open("x") as f:
                json.dump(data, f)
        return
    models = [("literal", None)] + [(m.stem, Cached(m)) for m in a.models]
    result = []
    for i in a.indices:
        terms, rows, info = read(a.root, i)
        n = info["n"]
        # Use the context vocabulary alone. No independent patient or
        # frequency information from the query can enter the fit.
        fitting = [r.intersection(terms) for r in rows[:n]]
        values = []
        for key, encoder in models:
            fit = PhraseGroups.learn(fitting, encoder=encoder, recover_dense=True)
            if fit is None:
                z = np.zeros((len(rows), 0))
            else:
                z = fit.project(rows)
            values.append((key, z))
        scores = list(diagnostic(simulate(i, n), values))
        result.extend({**info, **s} for s in scores)
        print(i, np.round([s["measured"] for s in scores], 3), elapsed(), flush=True)
    pd.DataFrame(result).to_csv(a.out, index=False, mode="x")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--n", type=int, default=4096)
    p.add_argument("--encode", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--models", type=Path, nargs="*", default=[])
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.encode and not args.out:
        p.error("supply an output cache")
    run(args)
