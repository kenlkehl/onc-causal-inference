"""Context-only reweighting without any historical marginal frequencies."""

import argparse
import time
from pathlib import Path

import numpy as np

from oci.estimator_lab.incidence import association, refine, sparse_axes

from .hints import alignment
from .history import DEVELOP
from .mixed_inputs import N, added


def fit(x, q, *, pars, r=None, d=None, p=None):
    sd = np.sqrt(p * (1.0 - p)).clip(0.05)
    ridge, mode, limit = pars
    power = {"spectral": 1.0, "balanced": 0.5, "deflate": 2.0}[mode]
    strength = (r * r).sum(0)
    # Penalize indicators already well predicted by strong edges. Allow for
    # weak edges expected from multiplicity alone using the null population.
    threshold = float(np.median(np.sum(d * d, axis=0)))
    weight = np.sqrt((ridge / (ridge + np.maximum(strength - threshold, 0.0))) ** power)
    a = weight[:, None] * r * weight[None, :]
    baseline = float(np.linalg.eigvalsh(weight[:, None] * d * weight[None, :])[-1])
    v, z = np.linalg.eigh(a)
    rank = min(limit, int((v > baseline * 1.1).sum()))
    axes = sparse_axes(z[:, ::-1][:, :rank]) * weight[:, None] / sd[:, None]
    if not axes.shape[1]:
        return np.empty((len(x) + len(q), 0)), rank, baseline, 0.0
    z = (x - p) @ axes
    m = z.std(0).clip(1.0e-9)
    a, b = refine(x, axes, m, p)
    return np.tanh(0.5 * ((np.vstack([x, q]) - p) @ a + b)), rank, baseline, v[-1]


def source(path, width=None):
    with np.load(path) as data:
        x = data["x"][:, :width].astype(float)
        q = data["q"][:, :width].astype(float)
    p = x.mean(0)
    sd = np.sqrt(p * (1.0 - p)).clip(0.05)
    r = association(x, p, sd, 1.2)
    d = association(np.random.default_rng(7719).permuted(x, axis=0), p, sd, 1.2)
    return x, q, p, r, d


def run(a):
    start = time.monotonic()
    x, q, p, r, d = source(a.source / (DEVELOP[a.i] + "_combined.npz"), a.width)
    lab = added(a.i)
    for mode in a.modes:
        for ridge in a.ridge:
            for limit in a.limit:
                f, rank, noise, signal = fit(x, q, pars=(ridge, mode, limit), r=r, d=d, p=p)
                v = alignment(lab.mean, f, N) ** 2
                print(
                    mode,
                    ridge,
                    limit,
                    rank,
                    f.shape[1],
                    round(noise, 2),
                    round(signal, 2),
                    round(v.mean(), 3),
                    np.round(v, 2),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("i", type=int)
    p.add_argument("--source", type=Path, default=Path("lab/enrichment"))
    p.add_argument("--modes", nargs="+", default=["spectral"])
    p.add_argument("--ridge", type=float, nargs="+", default=[0.1, 0.25, 0.6, 1.2])
    p.add_argument("--limit", type=int, nargs="+", default=[32])
    p.add_argument("--width", type=int)
    run(p.parse_args())
