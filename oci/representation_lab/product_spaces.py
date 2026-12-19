"""Univariate, pair and triple subspaces for a factual study.

A support is a set of measured columns. One product is a single direction
within a support. With two coordinates per measurement even a triple can
span eight directions. The cheap screen compares supports by the sum of
their standardized association scores. The regression uses the full Gram
matrix, including the correlations neglected by the screen.
"""

from dataclasses import dataclass
from math import comb

import numpy as np
import torch

from . import common_product


def coordinates(x, query):
    """Use midranks and an orthogonalized quadratic. Learn all transforms on x."""
    n = len(x)
    missing = np.isnan(x)
    use = missing.any(0) & (~missing.all(0))
    data = np.column_stack((x, missing[:, use]))
    other = np.column_stack((query, np.isnan(query)[:, use]))
    (u, slots), (s, _) = common_product.bases(data, other)
    # Center after clipping on columns containing rare categories.
    u = u - u[:n].mean(0)
    z = np.square(u)
    z -= z[:n].mean(0)
    denom = np.maximum((u[:n] ** 2).sum(0), 1.0e-12)
    z -= u * ((z[:n] * u[:n]).sum(0) / denom)
    z = z / np.maximum(z[:n].std(0), 0.15)
    z = np.clip(z, -3.0, 3.0)
    z -= z[:n].mean(0)
    z -= u * ((z[:n] * u[:n]).sum(0) / denom)
    z[:, z[:n].std(0) < 1.0e-7] = 0.0
    return np.stack((u, z), axis=-1), s[:, :, None], slots


def signals(a, y):
    """Search directly for prognosis, treatment and variation in response."""
    base = common_product.contrasts(a, y)
    change = base[:, 0] * base[:, 1]
    change -= change.mean()
    change -= base[:, 1] * np.mean(base[:, 1] * change)
    change /= max(1.0e-7, np.sqrt(np.mean(change**2)))
    return np.column_stack((base, change))


def _priorities(total, second, dots, n):
    ss = (second - total.square() / n).clamp_min(0.0)
    z2 = dots.square() / (ss[..., None] + 0.0225 * n)
    # Shape: prefix, prefix directions, suffix, suffix directions, target.
    first = z2[:, 0, :, 0]
    many = z2.sum((1, 3))
    effective = (ss / (ss + 0.0225 * n)).sum((1, 3)).clamp_min(1.0)[..., None]
    wide = (many - effective) / effective.sqrt()

    def joint(f):
        return torch.cat([f, torch.minimum(f[..., :1], f[..., 1:2])], dim=-1)

    return torch.stack([joint(first), joint(wide)], dim=0)


def scan(x, targets, d, *, keep=12, device="cpu", batch=512, precise=False):
    """Search all sets of d distinct indices. Retain top marginal and joint scores.

    Return two lists of supports. The first uses only each variable's first
    direction. The second uses its full basis. No column is screened out
    for a weak marginal treatment or outcome association.
    """
    n, p, r = x.shape
    if (
        d not in (2, 3)
        or targets.shape != (n, 3)
        or r not in (1, 2)
        or min(batch, keep, n) < 1
        or not np.isfinite(x).all()
        or not np.isfinite(targets).all()
    ):
        raise ValueError("invalid search matrix")
    if p < d:
        return (), ()
    dtype = torch.float64 if precise else torch.float32
    a = torch.as_tensor(np.ascontiguousarray(x), device=device, dtype=dtype)
    prefix = (
        torch.arange(p - 1, device=device)[:, None]
        if d == 2
        else torch.triu_indices(p - 1, p - 1, offset=1, device=device).T.contiguous()
    )
    b = torch.as_tensor(
        np.column_stack((np.ones(n), targets)), device=device, dtype=dtype
    )
    right = (a[:, :, :, None] * b[:, None, None, :]).reshape(n, -1)
    second = a.square().reshape(n, -1)
    features = a.permute(1, 2, 0).contiguous()
    suffix = torch.arange(p, device=device)
    tops = []
    ids = []
    for start in range(0, len(prefix), batch):
        k = prefix[start : start + batch]
        left = features.index_select(0, k[:, 0])
        if d == 3:
            left = (
                left[:, :, None] * features.index_select(0, k[:, 1])[:, None]
            ).flatten(1, 2)
        left = left.reshape(-1, n)
        design = (len(k), r ** (d - 1), p, r)
        T = (left @ right).reshape(*design, 4)
        squares = (left.square() @ second).reshape(design)
        score = _priorities(T[..., 0], squares, T[..., 1:], n)
        score.masked_fill_((k[:, -1, None] >= suffix)[None, :, :, None], -torch.inf)
        score = score.permute(0, 3, 1, 2).flatten(2)
        v, idx = score.topk(min(score.shape[-1], keep), dim=-1)
        tops.append(v)
        ids.append(idx + start * p)
    scores = torch.cat(tops, -1)
    v, k = scores.topk(min(keep, comb(p, d)), dim=-1)
    selected = torch.cat(ids, -1).gather(-1, k)
    if not bool(torch.isfinite(v).all()):
        raise ArithmeticError("no valid products")
    choices = torch.cat([prefix[selected // p], (selected % p)[..., None]], dim=-1)
    return tuple(
        tuple(sorted({tuple(term) for term in row.reshape(-1, d).tolist()}))
        for row in choices.cpu().numpy()
    )


def project(values, selections, n):
    if not selections:
        raise ValueError("empty block")
    ids = np.asarray(selections)
    out = values[:, ids[:, 0], :]
    for col in ids.T[1:]:
        out = (out[:, :, :, None] * values[:, col, None, :]).reshape(
            len(values), len(ids), -1
        )
    out = out - out[:n].mean(axis=0)
    out = out / np.maximum(0.15, out[:n].std(axis=0))
    out = out.clip(-4.0, 4.0)
    out -= out[:n].mean(axis=0)
    out *= (out[:n].std(axis=0) > 1e-6)[None]
    return out


@dataclass(frozen=True)
class Space:
    name: str
    order: int
    population: int
    support: tuple
    values: np.ndarray


def library(study, response, *, device="cpu", keep=12, batch=512):
    if np.shape(response) != (study.n,):
        raise ValueError("wrong observed response")
    smooth, binary, _ = coordinates(study.x, study.query)
    n = study.n
    p = smooth.shape[1]
    outcome = signals(study.a, response)
    choices = []
    for d in range(1, min(p, 3) + 1):
        if d == 1:
            simple = level = joint = tuple((j,) for j in range(p))
        else:
            simple, joint = scan(
                smooth[:n], outcome, d, keep=keep, device=device, batch=batch
            )
            level, _ = scan(
                binary[:n], outcome, d, keep=keep, device=device, batch=batch
            )
        for label, fields, indices in [
            ("rank", smooth[:, :, :1], simple),
            ("sign", binary, level),
            ("space", smooth, joint),
        ]:
            choices.append(
                Space(label, d, comb(p, d), indices, project(fields, indices, n))
            )
    return choices
