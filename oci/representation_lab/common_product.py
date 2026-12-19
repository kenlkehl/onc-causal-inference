"""Look for joint predictors of treatment choice and prognosis.

Search all distinct main, pair and three-factor products in a bounded basis.
Only records in the fitting fold contribute to the search, the transforms and
the evidence. A held patient's values are used only to compute the chosen
features for that patient. The scores are priorities, not p-values.
"""

from dataclasses import dataclass
from math import comb, log

import numpy as np
import torch
from scipy.special import expit

from oci.estimator_lab.candidates import Library


@dataclass(frozen=True)
class Screen:
    terms: np.ndarray
    shared: np.ndarray
    degree: np.ndarray
    prior: np.ndarray
    signature: tuple


def contrasts(a, y):
    """Two standardized, orthogonal directions in patient space."""
    if (
        a.ndim != 1
        or a.shape != y.shape
        or set(a) != {0.0, 1.0}
        or not np.isfinite(y).all()
    ):
        raise ValueError("invalid observed treatment or response")
    m = np.array([y[a == t].mean() for t in (0, 1)])
    x = np.column_stack((a - a.mean(), y - m[a.astype(int)]))
    return x / np.maximum(1e-7, np.sqrt(np.mean(x**2, axis=0)))


def bases(train, other):
    """Context ranks and two-sided signs. Ties get their midrank."""
    if (
        train.ndim != 2
        or other.ndim != 2
        or train.shape[1] != other.shape[1]
        or not len(train)
        or np.isinf(train).any()
        or np.isinf(other).any()
    ):
        raise ValueError("invalid measurements")
    n = len(train)
    raw = np.vstack((train, other))
    slots, vectors = [], []
    for j, x in enumerate(raw.T):
        r = np.sort(x[:n][np.isfinite(x[:n])])
        if len(r) < 2 or r[-1] <= r[0]:
            continue
        centered = (np.searchsorted(r, x) + np.searchsorted(r, x, side="right")) / len(
            r
        ) - 1.0
        centered[~np.isfinite(x)] = 0.0
        slots.append(j)
        vectors.append(centered)
    ranks = np.column_stack(vectors) if vectors else np.empty((len(raw), 0))
    for matrix in (ranks, np.sign(ranks)):
        z = matrix - matrix[:n].mean(axis=0)
        z /= np.maximum(0.15, z[:n].std(0))
        yield np.clip(z, -3.0, 3.0), tuple(slots)


def _score(total, squares, dots, n, floor):
    residual = (squares - total.square() / n).clamp_min(0)
    z2 = dots.square() / (residual + n * floor**2)
    # A high minimum requires evidence for both. The joint norm is a
    # second priority to avoid losing a strong one-sided association.
    return torch.stack((z2.amin(0), z2.sum(0) * 0.5))


def _top(score, flat, k):
    return torch.topk(score.flatten(1), min(k, flat), dim=1, sorted=True)


@torch.no_grad()
def ranked(
    x, s, order, *, device="cpu", keep=12, block=2048, floor=0.10, precise=False
):
    """Return weakest-link and joint-energy leaders for a single order.

    Use products of two columns times a block of all individual columns.
    Compute means, second moments and both cross-products by contraction.
    Memory never includes a patient by triple matrix.
    """
    if (
        order not in (1, 2, 3)
        or x.ndim != 2
        or not len(x)
        or s.shape != (len(x), 2)
        or min(keep, block) < 1
        or not np.isfinite(floor)
        or floor <= 0
        or not np.isfinite(x).all()
        or not np.isfinite(s).all()
        or not np.allclose(s.mean(0), 0.0, atol=1e-6)
    ):
        raise ValueError("invalid screening inputs")
    n, p = x.shape
    if p < order:
        return ((), ())
    dtype = torch.float64 if precise else torch.float32
    u = torch.as_tensor(np.ascontiguousarray(x), dtype=dtype, device=device)
    y = torch.as_tensor(s, dtype=dtype, device=device)
    if order == 1:
        score = _score(u.sum(0), u.square().sum(0), y.T @ u, n, floor)
        best, which = _top(score, p, keep)
    else:
        # Each prefix is increasing. Mask suffixes that repeat an index
        # or would enumerate the same product more than once.
        cols = torch.arange(p, device=device)
        prefix = (
            cols[:-1, None]
            if order == 2
            else torch.triu_indices(
                p - 1, p - 1, offset=1, device=device
            ).T.contiguous()
        )
        rhs = torch.cat((u, u * y[:, :1], u * y[:, 1:]), dim=1)
        sq = u.square()
        groups, indices = [], []
        for lo in range(0, len(prefix), block):
            parts = prefix[lo : lo + block]
            v = u.index_select(1, parts[:, 0])
            if order == 3:
                v = v * u.index_select(1, parts[:, 1])
            first, left, right = (v.T @ rhs).split(p, dim=1)
            second = v.square().T @ sq
            score = _score(first, second, torch.stack((left, right)), n, floor)
            score.masked_fill_(cols[None, :] <= parts[:, -1:], -torch.inf)
            val, ids = _top(score, p * len(parts), keep)
            groups.append(val)
            indices.append(ids + lo * p)
        joint = torch.cat(groups, dim=1)
        best, local = _top(joint, joint.shape[1], keep)
        which = torch.cat(indices, dim=1).gather(1, local)
    if order == 1:
        terms = which[..., None]
    else:
        terms = torch.cat((prefix[which // p], (which % p)[..., None]), dim=2)
    values = best.cpu().numpy()
    info = terms.cpu().numpy()
    return tuple(
        tuple(
            (tuple(int(j) for j in ids), float(v))
            for v, ids in zip(b, ix, strict=True)
            if np.isfinite(v)
        )
        for b, ix in zip(values, info, strict=True)
    )


def screen(train, held, a, y, *, device="cpu", keep=12, block=2048):
    """Estimate material balance features without a held response."""
    n = len(train)
    if n != len(a):
        raise ValueError("wrong number of observations")
    s = contrasts(a, y)
    matrix, evidence, degree, mass, keys = [], [], [], [], []
    for kind, (values, slots) in enumerate(bases(train, held)):
        p = len(slots)
        for d in range(1, 4):
            if d > p:
                continue
            top, energy = ranked(
                values[:n], s, d, device=device, keep=keep, block=block
            )
            m = comb(p, d) * 2
            scores = dict(top)
            for ids in dict.fromkeys([*scores, *(k for k, v in energy)]):
                v = np.prod(values[:, ids], axis=1)
                z = (v - v[:n].mean()) / max(0.10, v[:n].std())
                if z[:n].std() <= 1e-7:
                    continue
                matrix.append(z.clip(-4, 4))
                # A descriptive multiplicity adjustment. The null
                # approximation may not hold with correlated measurements.
                evidence.append(expit(scores.get(ids, -np.inf) - log(9 * m)))
                degree.append(d)
                mass.append(0.03 / m)
                keys.append((kind, tuple(slots[k] for k in ids)))
    data = np.column_stack(matrix) if matrix else np.empty((n + len(held), 0))
    return Screen(
        data,
        np.asarray(evidence),
        np.asarray(degree, int),
        np.asarray(mass),
        tuple(keys),
    )


def enrich(original, findings):
    """Expand the prior support of the outcome and propensity regressions."""
    if len(original.terms) != len(findings.terms):
        raise ValueError("unmatched patients")
    return Library(
        np.column_stack((original.terms, findings.terms)),
        np.r_[original.prior, findings.prior],
        np.r_[original.degree, findings.degree],
        original.block,
        original.native,
        original.scanned,
    )


def priority(findings, n):
    """Regularized balance directions. Limit the total weight at each order."""
    if not 0 < n < len(findings.terms):
        raise ValueError("missing fitting or test rows")
    weights = findings.shared.copy()
    for d in range(1, 4):
        use = findings.degree == d
        weights[use] /= max(1.0, weights[use].sum())
    return findings.terms[n:] * np.sqrt(weights / 3)
