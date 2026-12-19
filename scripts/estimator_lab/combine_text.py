"""Compress multiple frozen readers through tasks found in the text.

The new projection minimizes a weighted error of linear reconstruction
across anonymous lexical measurements and numeric anchors on auxiliary
patients. Its basis is then rotated for sparse loadings. Only the projection
and the original encoders are needed at prediction time.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from oci.estimator_lab.orient import Orientation, residualize, signature, whitening
from oci.estimator_lab.tokens import Vocabulary

from .auto_read import construct
from .history import cohorts
from .train_text import blocks


def load_targets(root, lex):
    vocab = Vocabulary.load(lex / "vocab.npz")
    off = len(vocab.words) + vocab.recent
    with np.load(lex / "auto.npz", allow_pickle=False) as f:
        spec = {k: f[k][:160] for k in ("presence", "counts")}
    spec["values"] = np.setdiff1d(
        np.arange(off, vocab.dimension - 4), np.arange(off, vocab.dimension - 4, 5)
    )
    out = []
    for _, array in blocks(root, lex, True):
        out.append(construct(array[:, 0], spec))
    return np.concatenate(out), np.cumsum([len(v) for v in spec.values()])


def moments(y, groups, z):
    # Only observed numeric measurements enter the covariance for a
    # channel. Avoid reliance on how a missing measurement is filled.
    keep = np.isfinite(y)
    a = keep.sum(0)
    mean = np.nansum(y, 0, dtype=float) / np.maximum(1, a)
    y = np.nan_to_num(y, nan=0.0).astype(np.float32)
    y -= mean.astype(np.float32) * keep
    sd = np.sqrt(np.sum(y**2, 0, dtype=float) / np.maximum(1, a))
    y /= np.maximum(sd.astype(np.float32), 1.0e-7)
    np.clip(y, -5.0, 5.0, out=y)
    c = np.zeros((y.shape[1], z.shape[1]))
    n = np.zeros(len(a))
    for g in np.unique(groups):
        ix = groups == g
        seen = keep[ix]
        t = y[ix]
        t -= seen * (t.sum(0) / np.maximum(1, seen.sum(0))).astype(np.float32)
        c += t.T @ z[ix].astype(np.float32)
        n += np.sum(t**2, axis=0)
    corr = c / np.sqrt(np.maximum(1.0, n * a))[:, None]
    total = np.sqrt(a / (a + 0.05 * len(y)))
    axes = corr / np.maximum(np.linalg.norm(corr, axis=1, keepdims=True), 0.01)
    duplicates = np.sum((axes @ axes.T) ** 6, axis=1)
    return corr * (total / np.sqrt(np.maximum(1.0, duplicates)))[:, None]


def project(cross, ends, weights):
    if len(ends) != len(weights) or min(weights) <= 0 or ends[-1] != len(cross):
        raise ValueError("need one weight for each channel type")
    result = cross.copy()
    lo = 0
    for mass, hi in zip(weights, ends, strict=True):
        result[lo:hi] *= np.sqrt(mass) / np.maximum(1.0e-7, np.linalg.norm(result[lo:hi]))
        lo = hi
    return result


def run(a):
    _, group, keep, _ = cohorts(a.root)
    start = time.monotonic()
    y, ends = load_targets(a.root, a.lex)
    if len(y) != keep.sum():
        raise ValueError("unaligned auxiliary patients")
    for spec in a.readers:
        stem, inputs = spec.split("=")
        names = inputs.split("+")
        x = np.column_stack([np.load(a.out / (key + ".npy"), mmap_mode="r") for key in names])
        if len(x) != len(keep):
            raise ValueError("bad rows")
        h = residualize(x[keep], group[keep])
        w = whitening(h)
        center = x[keep].mean(0, dtype=float)
        matrix = moments(y, group[keep], h @ w)
        print(stem, names, "cross", matrix.shape, round(time.monotonic() - start, 1), flush=True)
        for weight in a.weights:
            ratio = [float(t) for t in weight.split(",")]
            cross = project(matrix, ends, ratio)
            for size in a.size:
                for method in a.methods:
                    align = signature(cross, k=size, metric=method)
                    transform = Orientation(center, w @ align)
                    tag = (
                        stem
                        + str(size)
                        + "_"
                        + weight.replace(",", "x").replace(".", "p")
                        + "_"
                        + method
                    )
                    path = a.out / tag
                    if path.with_suffix(".npz").exists():
                        raise FileExistsError(path)
                    transform.save(path.with_suffix(".npz"))
                    np.save(path.with_suffix(".npy"), transform.apply(x).astype(np.float32))
                    path.with_suffix(".json").write_text(
                        json.dumps(
                            {"encoders": names, "weights": ratio, "k": size, "method": method}
                        )
                        + "\n"
                    )
                    print(
                        tag, transform.matrix.shape, round(time.monotonic() - start, 1), flush=True
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("readers", nargs="+")
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--lex", type=Path, default=Path("lab/lex"))
    p.add_argument("--out", type=Path, default=Path("lab/history"))
    p.add_argument("--weights", nargs="+", default=["1,1,1"])
    p.add_argument("--size", type=int, nargs="+", default=[80])
    p.add_argument("--methods", nargs="+", default=["fourth", "logcosh"])
    run(p.parse_args())
