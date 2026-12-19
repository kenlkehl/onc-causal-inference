"""Learn a redundant set of coordinates from recurring, predictable note features.

Input channels are defined by the training corpus. No field names or
response labels are required. The exported transformation can operate
on one encoder or the concatenation of several fitted encoders.
"""

import argparse
from pathlib import Path

import numpy as np

from oci.estimator_lab.orient import Orientation, residualize, signature, whitening
from oci.estimator_lab.tokens import Vocabulary

from .history import cohorts
from .train_text import blocks


def moments(y, z):
    """Center each measurement among records with that channel in a group."""
    finite = np.isfinite(y)
    n = finite.sum(0)
    y = np.nan_to_num(y.astype(np.float32))
    center = y.sum(0) / np.maximum(n, 1)
    t = (y - center.astype(np.float32)) * finite
    sd = np.sqrt(np.sum(t * t, axis=0) / np.maximum(n, 1))
    # Remove outliers and recompute centered scores after clipping.
    t = np.clip(t / np.maximum(sd.astype(np.float32), 1.0e-6), -5.0, 5.0)
    t -= (t.sum(0) / np.maximum(n, 1)).astype(np.float32) * finite
    return t.T @ z, np.sum(t * t, axis=0), n


def cross_view(root, lex, observations, width, rows):
    """Stability across disjoint auxiliary patients, within each disease.

    Hold the learned encoder fixed. A split checks reproducibility of
    associations, not generalization of the encoder that uses both halves.
    """
    ids = np.random.default_rng(842147).permutation(len(rows)) % 2
    sigma = np.zeros((2, width, observations.shape[1]))
    norm = np.zeros((2, width))
    count = np.zeros((2, width))
    pos = 0
    for ix, x in blocks(root, lex, True):
        sl = slice(pos, pos + len(ix))
        if not np.array_equal(rows[sl], ix):
            raise ValueError("changed training order")
        for j in range(2):
            use = ids[sl] == j
            c, v, n = moments(x[use, 0], observations[sl][use])
            sigma[j] += c
            norm[j] += v
            count[j] += n
        pos += len(ix)
    if len(rows) != pos:
        raise ValueError("incomplete auxiliary corpus")
    c = sigma / np.sqrt(np.maximum(1.0, count * norm))[:, :, None]
    # Penalize unreliable or rarely present channels. Every direction
    # reflects a distinct response that can be measured without a trial.
    freq = count.sum(0)
    reliability = np.sqrt(freq / (freq + len(rows) * 0.01))
    return (
        sigma.sum(0) / np.maximum(1.0, norm.sum(0) * freq)[:, None] ** 0.5,
        c[0] * c[1],
        reliability,
    )


def dictionary(cross, score, k=80, *, merge=True):
    """Choose directions with stable predictions and low mutual redundancy."""
    if (
        cross.ndim != 2
        or not len(cross)
        or score.shape != (len(cross),)
        or k < 1
        or not np.isfinite(cross).all()
        or not np.isfinite(score).all()
    ):
        raise ValueError("invalid candidate directions")
    length = np.linalg.norm(cross, axis=1)
    v = cross / np.maximum(length, 1.0e-10)[:, None]
    quality = np.where(length > 1.0e-7, score, 0.0)
    overlap = np.zeros(len(v))
    chosen = []
    for _ in range(k):
        merit = quality * (1.0 - overlap.clip(0, 1) ** 2)
        j = int(merit.argmax())
        if merit[j] < 1.0e-4:
            break
        axis = v[j]
        dot = v @ axis
        if merge:
            wt = np.sign(dot) * np.maximum(0.0, abs(dot) - 0.72) ** 2 * quality
            axis = wt @ v
            axis /= np.linalg.norm(axis)
        chosen.append(axis)
        overlap = np.maximum(overlap, abs(v @ axis))
        overlap[j] = 1.0
    if not chosen:
        raise ValueError("no stable directions")
    return np.column_stack(chosen)


def run(root, out, lex, models, options):
    _, pop, keep, _ = cohorts(root)
    rows = np.flatnonzero(keep)
    terms = {}
    for tag, group in models:
        x = np.column_stack([np.load(out / (name + ".npy")) for name in group])
        if len(x) != len(keep):
            raise ValueError("history size changed")
        h = residualize(x[rows], pop[rows])
        w = whitening(h)
        terms[tag] = (x, w, (h @ w).astype(np.float32))
    vocab = Vocabulary.load(lex / "vocab.npz")
    joint = np.column_stack([t[2] for t in terms.values()])
    full, products, freq = cross_view(root, lex, joint, vocab.dimension, rows)
    start = 0
    for tag, (x, w, values) in terms.items():
        sl = slice(start, start + values.shape[1])
        cross = full[:, sl]
        reliable = np.sqrt(np.clip(products[:, sl].sum(1), 0.0, 1.0)) * freq
        start += values.shape[1]
        for kind in options:
            if kind.startswith("select"):
                axes = dictionary(cross, reliable, int(kind[6:]))
            else:
                axes = signature(cross[reliable > 0.025], metric=kind)
            direction = Orientation(x[rows].mean(0, dtype=np.float64), w @ axes)
            name = tag + "_" + kind
            direction.save(out / (name + ".npz"))
            np.save(out / (name + ".npy"), direction.apply(x).astype(np.float32))
            print(name, direction.matrix.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", help="tag=model1+model2")
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--lex", type=Path, default=Path("lab/lex"))
    p.add_argument("--out", type=Path, default=Path("lab/history"))
    p.add_argument("--options", nargs="+", default=["select80", "logcosh"])
    a = p.parse_args()
    models = [(s.partition("=")[0], s.split("=")[-1].split("+")) for s in a.models]
    if len(models) != len({t for t, _ in models}):
        p.error("duplicate names")
    run(a.root, a.out, a.lex, models, a.options)
