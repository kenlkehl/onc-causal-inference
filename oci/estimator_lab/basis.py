"""Centered context transforms and unsupervised projections of dense representations."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Basis:
    raw: np.ndarray
    missing: np.ndarray
    block: np.ndarray
    sources: np.ndarray
    kurtosis: np.ndarray
    n: int


def standard(x, n, clip=None, allow_missing=False):
    """Center and scale using context only, dropping constant variables."""
    if allow_missing and not np.isfinite(x).all():
        ctx = x[:n]
        cnt = np.isfinite(ctx).sum(axis=0)
        center = np.nansum(ctx, axis=0) / np.maximum(cnt, 1)
        out = np.nan_to_num(x - center, copy=False)
    else:
        out = x - x[:n].mean(0)
    sd = np.sqrt(np.einsum("ij,ij->j", out[:n], out[:n]) / n)
    ids = np.flatnonzero(sd > 1e-10)
    out = np.ascontiguousarray(out[:, ids] / sd[ids])
    if clip is not None:
        np.clip(out, -clip, clip, out=out)
    return out


def whiten(z, n):
    """Discard only numerically singular directions. Fit entirely on context."""
    z = z.copy()
    ctx = z[:n]
    cnt = np.isfinite(ctx).sum(axis=0)
    z -= np.nansum(ctx, axis=0) / np.maximum(cnt, 1)
    np.nan_to_num(z, copy=False)
    if z.shape[1] == 0:
        return z
    vals, U = np.linalg.eigh(ctx.T @ ctx / n)
    good = vals > max(vals.max() * 1.0e-7, 1.0e-12)
    return z @ (U[:, good] / np.sqrt(vals[good]))


def polar(x):
    u, _, vt = np.linalg.svd(x, full_matrices=False)
    return u @ vt


def sources(block, n, iterations=36):
    """Symmetric tanh FastICA, fixed iteration budget.

    Start with random linear combinations of rows, independent of outcomes.
    Multiplying every row by an orthogonal matrix simply rotates this start.
    The returned directions can have arbitrary signs or order. No assertion of
    independent or identifiable clinical concepts is made.
    """
    d = block.shape[1]
    if d == 0:
        return block, np.zeros(0)
    z = np.ascontiguousarray(block[:n])
    # Fixed random row contrasts allow a like-for-like test under rotation.
    start = np.random.default_rng(840387).standard_normal((min(n, 2 * d), d))
    u = polar(z[: len(start)].T @ start)
    for _ in range(iterations):
        g = np.tanh(z @ u)
        step = z.T @ g / n - u * (1 - np.einsum("ij,ij->j", g, g) / n)
        new = polar(step)
        change = 1 - np.abs(np.einsum("ij,ij->j", new, u)).min()
        u = new
        if change < 1.0e-7:
            break
    result = block @ u
    return result, np.mean(result[:n] ** 4, axis=0) - 3


def basis(study, iterations=36):
    n = study.n
    full = np.concatenate([study.x, study.query])
    p = full.shape[1] - study.embedded
    raw = standard(full[:, :p], n, clip=4.0, allow_missing=True)
    missing = standard(np.isnan(full).astype(float), n, clip=6.0)
    z = whiten(full[:, p:], n)
    ic, kurtosis = sources(z, n, iterations)
    return Basis(raw, missing, z, ic, kurtosis, n)
