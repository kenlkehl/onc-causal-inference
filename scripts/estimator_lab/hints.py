"""Development study where none of the relevant quantities is explicitly named.

One record is a bag of unrelated code words in random order. Every word
can be misleading. The patient-level factors must be inferred from which
words behave similarly across patients. No response is used in this fit.
"""

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from oci.estimator_lab.incidence import Incidence, vocabulary


@dataclass
class Records:
    notes: list
    truth: np.ndarray
    mean: np.ndarray


def anonymous(count):
    # Random vocabulary assignments change for every study.
    return np.asarray(
        ["".join(chr(97 + (i // 26**j) % 26) for j in range(4)) for i in range(count)], dtype=object
    )


def histories(
    seed, n, strength=0.5, *, q=512, themes=12, clues=10, synonyms=2, width=500, ragged=False
):
    if (
        not (0 <= strength < 1.0)
        or clues * themes * synonyms > width
        or n < 16
        or clues < 2
        or not 1 <= synonyms <= 5
    ):
        raise ValueError("invalid clue design")
    rng = np.random.default_rng([819932, seed, n, themes, clues, synonyms, width])
    size = n + q
    truth = rng.choice(np.array([-1, 1], dtype=np.int8), size=(size, themes))
    signed = rng.choice([-1.0, 1.0], size=(themes, clues)) * strength
    if ragged:
        signed = np.clip(signed * rng.uniform(0.48, 1.40, size=signed.shape), -0.95, 0.95)
    # A clue may be absent for either underlying state and can have
    # either sign. Multiplicity and sign are hidden from every reader.
    flag = rng.random((size, themes, clues)) < 0.5 * (1.0 + truth[:, :, None] * signed)
    mean = np.tanh(((2.0 * flag - 1.0) * np.arctanh(signed)).sum(2))
    term = rng.integers(0, synonyms, size=flag.shape, dtype=np.int32)
    if ragged and synonyms == 2:
        term = (rng.random(flag.shape) < rng.uniform(0.15, 0.85, size=(themes, clues))).astype(
            np.int32
        )
    pos = term + synonyms * np.arange(clues * themes).reshape(themes, clues)
    v = clues * themes * synonyms
    keep = np.zeros((size, width), bool)
    i, j, k = np.nonzero(flag)
    keep[i, pos[i, j, k]] = True
    levels = rng.uniform(0.06, 0.53, size=width - v)
    keep[:, v:] = rng.random((size, width - v)) < levels
    tokens = anonymous(width)[rng.permutation(width)]
    # Give exactly the same representation interface as dated notes.
    # No word IDs, topic boundaries, synonyms or clue labels survive it.
    notes = []
    for row in keep:
        words = tokens[row]
        rng.shuffle(words)
        split = len(words) // 2
        notes.append(
            [
                {"day_from_index": -32, "text": " ".join(words[:split])},
                {"day_from_index": -5, "text": " ".join(words[split:])},
            ]
        )
    return Records(notes, truth, mean)


def features(notes, n, methods, *, cutoff=2.0):
    scan, x, present = vocabulary(notes[:n])
    if not present.all():
        raise ValueError("missing context record")
    from oci.estimator_lab.incidence import _texts

    q = scan.transform(list(_texts(notes[n:])))
    for name in methods:
        if name == "all":
            yield name, np.vstack([x.toarray(), q.toarray()]).astype(float)
            continue
        model = Incidence.fit(x, method=name, cutoff=cutoff)
        yield name, np.vstack([model.transform(x), model.transform(q)])


def match(y, x):
    # Only for measuring retention. Matched directions and projections
    # never enter the actual estimators.
    def centered(z):
        z = z - z.mean(0)
        return z / np.maximum(1e-10, np.linalg.norm(z, axis=0))

    corr = np.abs(centered(y).T @ centered(x))
    row, col = linear_sum_assignment(-corr)
    aligned = np.zeros(y.shape[1])
    aligned[row] = corr[row, col]
    return aligned**2


def alignment(truth, x, n):
    """Match on context only, report squared correlation on separate rows.

    This privileged diagnostic uses an evaluation label to choose a
    permutation. The mapping must never be used for response prediction.
    """

    def corr(a, b):
        def center(z):
            z = z - z.mean(0)
            return z / np.maximum(1.0e-10, np.linalg.norm(z, axis=0))

        return center(a).T @ center(b)

    train = corr(truth[:n], x[:n])
    row, col = linear_sum_assignment(-np.abs(train))
    out = np.zeros(truth.shape[1])
    measured = corr(truth[n:], x[n:])[row, col]
    out[row] = measured * np.sign(train[row, col])
    return out


def diagnostic_separate(records, n, x):
    first = alignment(records.truth, x, n)
    second = alignment(records.mean, x, n)
    return {
        "width": x.shape[1],
        "latent": np.mean(first**2),
        "measured": np.mean(second**2),
        "wrong": np.mean(first < 0.0),
        "resolved": np.mean(first > np.sqrt(0.50)),
        "recoverable": np.mean(records.mean[n:] ** 2),
    }


def diagnostic(records, n, x):
    truth = records.truth[n:].astype(float)
    mean = records.mean[n:]
    score = match(truth, x[n:])
    desired = match(mean, x[n:])
    return {
        "width": x.shape[1],
        "latent": score.mean(),
        "measured": desired.mean(),
        "resolved": (score > 0.5).mean(),
        "recoverable": np.mean(mean**2),
    }


def check(a):
    start = time.monotonic()
    frames = []
    for n in a.count:
        for seed in a.seeds:
            for s in a.strength:
                z = histories(seed, n, s, ragged=a.ragged)
                for name, x in features(z.notes, n, a.methods, cutoff=a.cutoff):
                    frames.append(
                        dict(n=n, seed=seed, strength=s, method=name, **diagnostic(z, n, x))
                    )
                    print(
                        n,
                        seed,
                        s,
                        name,
                        x.shape[1],
                        round(float(frames[-1]["latent"]), 3),
                        round(float(frames[-1]["recoverable"]), 3),
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
    pd.DataFrame(frames).to_csv(a.out, index=False, mode="x")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--count", nargs="+", type=int, default=[4096, 20000])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--strength", nargs="+", type=float, default=[0.34, 0.48, 0.64])
    p.add_argument("--methods", nargs="+", default=["all", "pca", "rotate", "sparse", "smooth"])
    p.add_argument("--ragged", action="store_true")
    p.add_argument("--cutoff", type=float, default=2.0)
    check(p.parse_args())
