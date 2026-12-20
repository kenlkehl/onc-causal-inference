"""Averaging binary partitions in a residual treatment regression.

Learn cut points on context rows alone. Scan every intersection and every
parity of up to three distinct measurements on the specified grids.
No univariate association filter, selection labels or simulator inputs.
"""

from dataclasses import dataclass
from itertools import product
from math import comb, log

import numpy as np
import torch

GRIDS = {
    1: (0.0625, 0.125, 0.25, 0.5, 0.75, 0.875, 0.9375),
    2: (0.25, 0.5, 0.75),
    3: (0.5,),
}
ORDER = (0.40, 0.35, 0.25)
SCALES = (0.15, 0.40, 0.80)
ACTIVE = 0.5


@dataclass(frozen=True)
class Result:
    # Both sums include the probability mass given to a common effect.
    # A constant shift of the curve has no effect after anchoring.
    change: np.ndarray
    probabilities: np.ndarray
    contrast_count: int
    columns: int


def splits(x, q):
    """Thresholds nearest each requested empirical fraction, respecting ties.

    Missing continuous values get their study median. A nonconstant
    missingness flag also enters as a candidate. Do not change a feature
    because of its availability or distribution in prediction rows.
    """
    x = np.asarray(x, float)
    q = np.asarray(q, float)
    if (
        x.ndim != 2
        or not len(x)
        or q.ndim != 2
        or not len(q)
        or x.shape[1] != q.shape[1]
        or np.isinf(x).any()
        or np.isinf(q).any()
    ):
        raise ValueError("expected matched measurement matrices")
    active = np.isfinite(x).any(axis=0)
    x, q = x[:, active], q[:, active]
    missing = np.isnan(x).any(axis=0)
    center = np.nanmedian(x, axis=0)
    filled = [
        np.column_stack((np.where(np.isnan(z), center, z), np.isnan(z[:, missing])))
        for z in (x, q)
    ]
    all_rows = np.vstack(filled)
    fractions = np.asarray(GRIDS[1])
    columns = []
    for data, future in zip(filled[0].T, all_rows.T, strict=True):
        values, counts = np.unique(data, return_counts=True)
        if len(values) < 2:
            continue
        counts = counts.cumsum()[:-1] / len(x)
        ix = np.argmin(abs(counts[:, None] - fractions), axis=0)
        # Use the midpoint, taking care that adjacent floats can round to
        # the larger endpoint, especially for recorded integer-like codes.
        lo, hi = values[ix], values[ix + 1]
        cut = np.minimum(lo / 2 + hi / 2, np.nextafter(hi, lo))
        columns.append(future[:, None] > cut)
    if not columns:
        return {}
    b = np.stack(columns, axis=1)
    return {
        k: b[:, :, np.searchsorted(fractions, grid)].reshape(len(b), -1)
        for k, grid in GRIDS.items()
    }


def residuals(a, r, u):
    """Moments for an R regression after profiling a common treatment effect."""
    a, r, u = [np.asarray(v, float) for v in (a, r, u)]
    if (
        a.ndim != 1
        or len(a) < 2
        or a.shape != r.shape
        or r.shape != u.shape
        or not np.isfinite((a, r, u)).all()
        or not np.isin(a, [0, 1]).all()
        or np.any((a - r < 0) | (a - r > 1))
        or r @ r < 1.0e-10
    ):
        raise ValueError("invalid factual residuals")
    z = r * (u - r * ((r @ u) / (r @ r)))
    return np.column_stack((np.ones(len(a)), a, r * r, z, z * z))


def partition(order):
    """Walsh coefficients of all cell indicators, plus one parity partition.

    Bits of a subset index specify which columns of the design to multiply.
    The last variable is always the most significant bit. Each column maps
    the product basis to a candidate binary indicator.
    """
    if order not in GRIDS:
        raise ValueError("unsupported interaction order")
    if order == 1:
        return np.array([[0.5], [0.5]]), np.ones(1)
    t = 2**order
    masks = np.arange(t)[:, None] & (1 << np.arange(order)) != 0
    signs = np.array(list(product((-1, 1), repeat=order)))
    cells = np.prod(np.where(masks[:, None, :], signs[None, :, :], 1), axis=-1) / t
    parity = np.zeros(t)
    parity[[0, -1]] = 0.5
    return np.column_stack((cells, parity)), np.r_[np.full(t, 0.65 / t), 0.35]


def evidence(local, total, scales):
    """Log integrated working likelihood and posterior mean slope.

    The variance of the efficient score can vary by subgroup. Shrink a
    sandwich estimate towards a common noise level to protect small cells.
    Invalid partitions are assigned to the common effect.
    """
    count, a, w, score, q = local.unbind(-1)
    n, nt, weight, _, noise = total.unbind()
    f = (w / weight).clamp(0, 1)
    info = (weight * f * (1 - f)).clamp_min(0)
    accept = (
        (a >= 5)
        & (count - a >= 5)
        & (nt - a >= 5)
        & (n - nt - count + a >= 5)
        & (info > 0.5)
    )
    global_var = (noise / weight).clamp_min(1.0e-12)
    sandwich = (1 - f).square() * q + f.square() * (noise - q)
    var = torch.maximum((sandwich + 8 * global_var) / (info + 8), 0.5 * global_var)
    # Under a common effect the variance for the score is info * var.
    # The alternative mean is info * slope, with a mixture Gaussian prior.
    gain = scales.square() / (var[..., None] + info[..., None] * scales.square())
    post = score[..., None] * gain
    logit = (
        score[..., None] * post / var[..., None]
        - torch.log1p(info[..., None] * scales.square() / var[..., None])
    ) * 0.5
    value = torch.logsumexp(logit, -1) - log(len(scales))
    slope = (post * torch.softmax(logit, dim=-1)).sum(-1)
    return torch.where(accept, value, 0.0), torch.where(accept, slope, 0.0), accept


def polynomial(left, right, coef):
    """Apply a weighted sum of subgroup indicators to new patients.

    left has every product on the prefix, including its empty product.
    right has columns for the last factor. All sums are over the candidate
    library, never over patients. Neither examples nor hypotheses are pruned.
    """
    a, b = coef.chunk(2, -1)
    c = a.sum(1).reshape(-1)
    d = b.transpose(1, 2).reshape(-1, right.size(1))
    h = left.flatten(1)
    return h @ c + ((h @ d) * right).sum(dim=1)


def tiles(order, terms, n, h, size):
    """Generate sufficient statistics, keeping the patient x library array implicit.

    Iterate over sorted prefixes and vary the last variable over all
    remaining columns. Mask repetitions of the same original measurement.
    """
    width = terms.size(1)
    splits = len(GRIDS[order])
    x, q = terms[:n], terms[n:]
    total = h.sum(0)
    basic = x.T @ h
    ones = q.new_ones(len(q), 1)
    if order == 1:
        yield (
            torch.stack((total.expand_as(basic), basic), 1).unsqueeze(0),
            ones[:, :, None],
            q,
            x.new_ones((1, width), dtype=torch.bool),
        )
        return
    grouped = (x[:, :, None] * h[:, None, :]).reshape(n, -1)
    pairs = (x.T @ grouped).view(width, width, -1)
    if order == 2:
        first = np.arange(width - splits)
        second = first
    else:
        second, first = np.tril_indices(width - 1, k=-1)
    start = 0
    while start < len(second):
        lower = int(second[start] // splits + 1) * splits
        count = max(1, min(size // (width - lower), 16_000_000 // n))
        use = slice(start, start + count)
        i, j = (
            torch.as_tensor(idx[use].copy(), device=x.device) for idx in (first, second)
        )
        start += count
        right = q[:, lower:]
        valid = (
            torch.arange(lower, width, device=x.device)[None, :] // splits
            > j[:, None] // splits
        )
        prefix = [total.expand(len(i), -1), basic[i]]
        full = [basic[None, lower:].expand(len(i), -1, -1), pairs[i, lower:]]
        left = [ones.expand(len(q), len(i)), q[:, i]]
        if order == 3:
            p = (x[:, i] * x[:, j]).T @ grouped[:, lower * h.size(1) :]
            full.extend([pairs[j, lower:], p.view(len(i), width - lower, -1)])
            prefix.extend([basic[j], pairs[i, j]])
            left.extend([q[:, j], q[:, i] * q[:, j]])
        moments = torch.stack(
            [v[:, None, :].expand(-1, width - lower, -1) for v in prefix] + full, 2
        )
        yield moments, torch.stack(left, -1), right, valid


@torch.no_grad()
def scan(x, q, a, r, u, unit, *, device="cpu", size=32768, double=False):
    """Marginalize a single nonconstant partition with a proper finite prior.

    unit is a positive response scale learned on context data. Grids and
    coefficient scales are common to all studies. Query rows cannot affect
    the basis, the posterior weights, or the prediction of another row.
    """
    if (
        not np.isfinite(unit)
        or unit <= 0
        or not isinstance(size, int)
        or size <= 0
        or len(x) != len(a)
    ):
        raise ValueError("invalid observed unit, tile or length")
    details = residuals(a, r, u)
    grid = splits(x, q)
    null = np.r_[1.0, 0.0, 0.0, 0.0]
    if not grid or details[:, -1].sum() < 1e-18:
        return Result(np.zeros(len(q)), null, 0, 0 if not grid else grid[3].shape[1])
    dtype = torch.float64 if double else torch.float32

    def tensor(x):
        return torch.as_tensor(x, dtype=dtype, device=device)

    h = tensor(details)
    total = h.sum(0)
    scales = tensor(SCALES) * unit
    width = grid[3].shape[1]
    order_prior = np.array(ORDER[:width])
    order_prior /= order_prior.sum()
    # Sum signed coefficients block by block with one common log offset.
    log_scale = tensor(log(1 - ACTIVE))
    result = tensor(np.zeros(len(q)))
    mass = tensor(null)
    candidates = 0
    for order, prior in enumerate(order_prior, start=1):
        t = tensor(grid[order]) * 2 - 1
        basis, share = partition(order)
        number = comb(width, order) * len(GRIDS[order]) ** order
        candidates += number * len(share)
        offset = tensor(np.log(share) + log(ACTIVE * prior / number))
        basis = tensor(basis)
        for moments, left, right, valid in tiles(order, t, len(a), h, size):
            stats = (moments.transpose(-2, -1) @ basis).transpose(-2, -1)
            value, slope, ok = evidence(stats, total, scales)
            post = (value + offset).masked_fill(~valid[..., None], -torch.inf)
            peak = torch.maximum(log_scale, post.amax())
            shrink = (log_scale - peak).exp()
            weights = (post - peak).exp()
            additions = weights * ok
            mass = mass * shrink
            mass[0] += (weights * (~ok)).sum()
            mass[order] += additions.sum()
            coefs = (weights * slope) @ basis.T
            result = result * shrink + polynomial(left, right, coefs)
            log_scale = peak
    denom = mass.sum()
    estimate = (result / denom).double().cpu().numpy()
    probabilities = (mass / denom).double().cpu().numpy()
    if (
        not np.isfinite(estimate).all()
        or not np.isclose(probabilities.sum(), 1.0)
        or (probabilities < 0).any()
    ):
        raise ArithmeticError("invalid evidence normalization")
    return Result(estimate, probabilities, candidates, width)
