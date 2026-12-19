"""Candidate interactions in context only. Products need no marginal signal."""

import math
from dataclasses import dataclass

import numpy as np

from .basis import basis, standard


@dataclass(frozen=True)
class Library:
    # Values include both the context and the queries. Selection and
    # standardization use context exclusively. Weights are per term.
    terms: np.ndarray
    prior: np.ndarray
    degree: np.ndarray
    block: np.ndarray
    native: np.ndarray
    scanned: tuple


def labels(t, y):
    """Four context score directions, with no assumptions about arm placement."""
    o = t == 1

    def scale(u):
        return u / max(1.0e-8, np.linalg.norm(u))

    s0 = scale(np.where(o, 0, y - y[~o].mean()))
    s1 = scale(np.where(o, y - y[o].mean(), 0))
    return np.column_stack([scale(t - t.mean()), s0, s1, scale(s1 - s0)])


def top(v, limit):
    return np.argpartition(v, -limit)[-limit:] if len(v) > limit else np.arange(len(v))


def search(ctx, scores, order, limit):
    """Rank by a bounded first pass. Refit all retained terms on their true scale.

    For triples, contract two factors at a time, summing only over patients.
    Avoid a context by P^3 temporary. Every combination enters a score even
    when no constituent or pair predicts treatment or outcome on its own.
    """
    _n, p = ctx.shape
    if p < order:
        return np.zeros((order, 0), dtype=int)
    if math.comb(p, order) <= limit:
        import itertools

        return np.array(list(itertools.combinations(range(p), order))).T
    x = np.ascontiguousarray(ctx, dtype=np.float32)
    s = np.ascontiguousarray(scores, dtype=np.float32)

    # Treat the two-arm difference as a derived score to avoid a fourth matmul.
    def priority(products, y):
        prod = np.stack([(products.T @ (y * c[:, None])) for c in s[:, :3].T])
        a, b, c = prod
        return np.maximum.reduce(
            [np.abs(a), np.abs(b), np.abs(c), np.abs(b - c) * np.float32(2**-0.5)]
        )

    if order == 2:
        u, v = np.triu_indices(p, 1)
        vals = priority(x, x)[u, v]
        take = top(vals, limit)
        return np.vstack((u[take], v[take]))
    if order != 3:
        raise ValueError("expected pairs or triples")
    parts = []
    best = []
    # Each chunk shares a range of second indices. No full cube in memory.
    step = max(2, min(64, 2048 // p))
    for b in range(1, p - 1, step):
        end = min(p - 1, b + step)
        i, j = np.where(np.arange(end - 1)[:, None] < np.arange(b, end))
        j += b
        products = x[:, i] * x[:, j]
        vals = priority(products, x[:, b + 1 :])
        vals[np.arange(b + 1, p) <= j[:, None]] = -np.inf
        ix = top(vals.ravel(), limit)
        ix = ix[np.isfinite(vals.ravel()[ix])]
        l, k = np.unravel_index(ix, vals.shape)
        parts.append(np.vstack([i[l], j[l], k + b + 1]))
        best.append(vals.ravel()[ix])
    return np.hstack(parts)[:, top(np.concatenate(best), limit)]


def make_library(study, response, *, order=3, triples=84, limit=48, unmix=True):
    n = study.n
    b = basis(study, 36 if unmix else 0)
    z = (b.sources if unmix else b.block).copy()
    if unmix:
        z[:, b.kurtosis < -1.3] = np.sign(z[:, b.kurtosis < -1.3])
    z = standard(z, n, 4.0)
    x = np.column_stack([b.raw, z])
    scores = labels(study.a, response)
    parts = []
    probs = []
    degree = []
    count = [x.shape[1], 0, 0]

    def add(values, mass, d, number=None):
        if not values.shape[1]:
            return
        number = values.shape[1] if number is None else number
        parts.append(values)
        probs.append(np.full(values.shape[1], mass / number))
        degree.append(np.full(values.shape[1], d))

    add(x, 0.56, 1)
    add(b.missing, 0.055, 1)
    smooth = (np.abs(x[:n]) < 0.8).mean(axis=0) > 0.15
    variable = x[:, smooth]
    add(standard(variable**2, n, 4.0), 0.05, 1)
    # Include robust signed and linear products, splitting the search budget.
    cut = np.median(x[:n], axis=0)
    signs = np.where(x > cut, 1.0, np.where(x < cut, -1.0, 0.0))
    add(standard(signs[:, smooth], n, 3.0), 0.055, 1)
    for d, mass in [(2, 0.18), (3, 0.10)]:
        if d > order or x.shape[1] < d:
            continue
        ids = np.arange(x.shape[1])
        if d == 3 and triples and len(ids) > triples:
            # Fast mode. All-pairs scan above is unrestricted. For wide
            # tables, prioritize features with any evidence plus a subset
            # independent of response. Full search is available with triples=0.
            rank = np.max(np.abs(x[:n].T @ scores), axis=1)
            if z.shape[1]:
                rank[-z.shape[1] :] += 2.0
            free = top(rank, triples * 2 // 3)
            other = np.setdiff1d(ids, free)
            subset = np.random.default_rng(9517).choice(
                other, size=triples - len(free), replace=False
            )
            ids = np.sort(np.r_[free, subset])
        count[d - 1] = math.comb(len(ids), d)
        views = [x]
        if smooth.any():
            views.append(signs)
        for matrix in views:
            # Limit the leverage of extreme products during the score pass.
            mat = matrix[:, ids]
            scoremap = np.clip(mat[:n], -2.0, 2.0)
            scoremap = scoremap / np.maximum(1.0e-6, np.sqrt((scoremap**2).mean(axis=0)))
            idx = search(scoremap, scores, d, limit)
            values = mat[:, idx[0]] * mat[:, idx[1]]
            if d == 3:
                values *= mat[:, idx[2]]
            add(standard(values, n, 4.0), mass / len(views), d, math.comb(x.shape[1], d))
    vals = np.column_stack(parts) if parts else np.empty((len(x), 0))
    return Library(
        vals,
        np.concatenate(probs) if probs else np.array([]),
        np.concatenate(degree) if degree else np.array([], int),
        b.block,
        b.raw,
        tuple(count),
    )
