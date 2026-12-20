"""Calibrate an average contrast using interaction moments of patient vectors.

Each column of the supplied treatment and response arrays is an independent
fit on the same rows. Grouping these fits lets us reuse the covariate-only
kernels. The method considers a common residual effect, so it can target a
different quantity from the ATE when the response varies by patient.
"""

from dataclasses import dataclass

import numpy as np
import torch

NAMES = ("H", "L", "HH", "HL", "LL", "HHH", "HHL", "HLL", "LLL")
METHODS = ("unadjusted", "linear", "pair", "triple", "guarded")


def directions(x, *, head=24, standardize=False):
    """Construct two scaled principal subspaces using study patients only."""
    z = np.asarray(x, dtype=float)
    if z.ndim != 2 or len(z) < 8 or z.shape[1] < 2 or np.isinf(z).any() or head < 1:
        raise ValueError("expected a study matrix with at least two columns")
    mask = np.isfinite(z)
    missing = (~mask.all(0)) & mask.any(0)
    mean = np.nansum(z, axis=0) / np.maximum(mask.sum(0), 1)
    z = np.where(mask, z - mean, 0.0)
    if missing.any():
        flags = mask[:, missing].astype(float)
        z = np.column_stack((z, flags - flags.mean(0)))
    if standardize:
        z /= np.maximum(z.std(0), 1.0e-10)
    val, vec = np.linalg.eigh(z.T @ z / len(z))
    keep = np.flatnonzero(val > max(1.0e-12, 1.0e-6 * val[-1]))[::-1]
    if len(keep) < 2:
        raise ValueError("expected at least two varying directions")
    q = (z @ vec[:, keep]) / np.sqrt(val[keep])
    # Limit individual leverage in either block. Multiplying the whole
    # vector by one scalar preserves rotations within that block.
    split = min(head, max(1, len(keep) // 2))

    def limit(v):
        size = np.sqrt(np.mean(v**2, axis=1, keepdims=True))
        return v / np.maximum(size / 2.5, 1.0)

    return limit(q[:, :split]), limit(q[:, split:])


def observations(a, y, n):
    a, y = (np.asarray(v, dtype=float) for v in (a, y))
    if (
        a.ndim != 2
        or len(a) != n
        or a.shape != y.shape
        or not a.shape[1]
        or not np.isin(a, [0.0, 1.0]).all()
        or not np.isfinite(y).all()
        or np.minimum(a.sum(0), n - a.sum(0)).min() < 2
    ):
        raise ValueError(
            "one observation per patient and at least two per arm required"
        )
    return a, y


def unique_columns(a):
    """Share an assignment matmul when outcomes have identical assignments."""
    seen = {}
    ix = []
    rows = []
    for j, col in enumerate(a.T):
        key = col.tobytes()
        if key not in seen:
            seen[key] = len(ix)
            ix.append(j)
        rows.append(seen[key])
    return np.asarray(ix), np.asarray(rows)


@dataclass(frozen=True)
class Moments:
    n: int
    trace: np.ndarray
    gram: np.ndarray
    aa: np.ndarray
    ay: np.ndarray


@torch.no_grad()
def project(basis, a, y, *, block=256, device="cpu"):
    """Contract centered zero-diagonal kernel matrices in row blocks.

    Return their Frobenius Gram matrix, A'B A and A'B Y for each study.
    Each unprojected kernel has centered trace n-1 after scaling. No n by n
    array is retained. The formulas are checked against explicit matrices.
    """
    x, z = basis
    n = len(x)
    if (
        x.ndim != 2
        or z.ndim != 2
        or len(z) != n
        or not x.shape[1]
        or not z.shape[1]
        or n < 8
        or block < 1
        or not np.isfinite(x).all()
        or not np.isfinite(z).all()
    ):
        raise ValueError("invalid subspaces")
    a, y = observations(a, y, n)
    pick, idx = unique_columns(a)
    opt = {"dtype": torch.float64, "device": device}
    left, right, at, yt = [
        torch.as_tensor(np.ascontiguousarray(u), **opt)
        for u in (x, z, a - a.mean(0), y - y.mean(0))
    ]
    minimal = at[:, pick].contiguous()
    lookup = torch.as_tensor(idx, device=device)
    k = len(NAMES)
    gram = torch.zeros((k, k), **opt)
    aa = torch.zeros((k, a.shape[1]), **opt)
    ay = torch.zeros_like(aa)
    row = torch.empty((k, n), **opt)
    diag = torch.zeros(k, **opt)
    for start in range(0, n, block):
        s = slice(start, start + block)
        h = left[s] @ left.T / left.shape[1]
        low = right[s] @ right.T / right.shape[1]
        items = torch.stack(
            (
                h,
                low,
                h * h,
                h * low,
                low * low,
                h**3,
                h * h * low,
                h * low * low,
                low**3,
            )
        )
        diagonal = items.diagonal(offset=start, dim1=1, dim2=2)
        diag += diagonal.sum(1)
        diagonal.zero_()
        row[:, s] = items.sum(2)
        flat = items.flatten(1)
        gram += flat @ flat.T
        applied = (items @ minimal).index_select(2, lookup)
        aa += (applied * at[s]).sum(1)
        ay += (applied * yt[s]).sum(1)
        del items, flat, diagonal, applied
    # Remove a constant and all patient-specific row and column effects
    # among off-diagonal entries. Use centered A,Y so that only the diagonal
    # of this correction has to be restored in the bilinear forms.
    total = row.sum(1)
    trace = diag * (1.0 - 1.0 / n) - total / n
    if (trace < 1.0e-8).any():
        raise ValueError("degenerate kernel")
    shift = 2 * row / (n - 2) - total[:, None] / ((n - 1) * (n - 2))
    aa += shift @ (at * at)
    ay += shift @ (at * yt)
    gram -= 2 * (row @ row.T) / (n - 2)
    gram += torch.outer(total, total) / ((n - 1) * (n - 2))
    scale = (n - 1) / trace
    gram *= torch.outer(scale, scale)
    aa *= scale[:, None]
    ay *= scale[:, None]
    return Moments(n, *[v.cpu().numpy() for v in (trace, gram, aa, ay)])


def coefficients(terms, order, *, scale=0.05):
    """Minimum-variance weights under a quadratic bias penalty."""
    if order not in (1, 2, 3) or scale <= 0 or not np.isfinite(scale):
        raise ValueError("expected a degree from one to three and a positive scale")
    k = sum(len(b) <= order for b in NAMES)
    inverse = terms.gram[:k, :k] + np.eye(k) / scale**2
    b = np.linalg.solve(inverse, np.full(k, terms.n - 1.0))
    return np.pad(b, (0, len(NAMES) - k))


def reference_sd(gram, coef, n, counts):
    """Exact permutation standard deviation of the off-diagonal form.

    Assumes simple randomization conditional on treated count. This is a
    reference, not a claim of randomization in an observational study.
    """
    m = np.asarray(counts, dtype=float)
    rate = m * (m - 1) * (n - m) * (n - m - 1) / (n * (n - 1) * (n - 2) * (n - 3))
    return np.sqrt(2.0 * max(0.0, coef @ gram @ coef) * rate)


@dataclass(frozen=True)
class Result:
    slope: dict
    arms: dict
    test: np.ndarray
    weight: np.ndarray
    limited: np.ndarray


def contrast(a, y, terms, *, scale=0.05):
    a, y = observations(a, y, terms.n)
    if terms.aa.shape != (len(NAMES), a.shape[1]) or terms.ay.shape != terms.aa.shape:
        raise ValueError("different observation dimensions")
    ac = a - a.mean(0)
    aa = (ac * ac).sum(0)
    ay = (ac * (y - y.mean(0))).sum(0)
    beta = {"unadjusted": ay / aa}
    bands = []
    limited = []
    last = np.zeros(len(NAMES))
    for d, name in enumerate(("linear", "pair", "triple"), 1):
        b = coefficients(terms, d, scale=scale)
        explained = b @ terms.aa
        # An unstable residual variance can otherwise reverse the sign of
        # an estimate or result in an arbitrarily large treatment coefficient.
        amount = np.minimum(1.0, 0.8 * aa / np.maximum(explained, 0.1 * aa))
        limited.append(amount < 1.0)
        beta[name] = (ay - amount * (b @ terms.ay)) / (aa - amount * explained)
        if d > 1:
            change = b - last
            test = reference_sd(terms.gram, change, terms.n, a.sum(0))
            bands.append((change @ terms.aa) / np.maximum(test, 1.0e-10))
        last = b

    z = np.stack(bands)
    strength = 1.0 - (3.0 / np.maximum(3.0, z)) ** 2
    strength[0] = np.maximum(strength[0], strength[1])
    beta["guarded"] = (
        beta["linear"]
        + strength[0] * (beta["pair"] - beta["linear"])
        + strength[1] * (beta["triple"] - beta["pair"])
    )
    p = a.mean(0)
    avg = y.mean(0)
    arms = {k: np.stack([avg - p * v, avg + (1.0 - p) * v], 1) for k, v in beta.items()}
    return Result(beta, arms, z, strength, np.stack(limited))


def estimate(x, a, y, *, standardize=False, head=24, block=256, device="cpu"):
    """Jointly evaluate independent candidate contrasts in the input units.

    x contains only pretreatment measurements. Each column in a,y represents
    a treatment and its factual response. Bounded predictions may be clipped
    by the caller. Preprocess censoring before calling this routine.
    """
    basis = directions(x, head=head, standardize=standardize)
    terms = project(basis, a, y, block=block, device=device)
    return contrast(a, y, terms)
