"""Post-fit decomposition of information about *all* distinct-channel products.

The inputs to these diagnostics are paired predictions of measurement
summaries and their values among other patients. No treatment responses,
selected channel identities or treatment-effect labels are used.
"""

from dataclasses import dataclass
from math import perm

import numpy as np


def distinct(a, b=None, c=None):
    """Average of products over ordered draws of distinct last-axis indices."""
    k = a.shape[-1]
    if b is None:
        if c is not None:
            raise ValueError("missing second factor")
        return a.mean(-1)
    if a.shape != b.shape or k < 2:
        raise ValueError("two aligned groups required")
    u = a.sum(-1)
    v = b.sum(-1)
    uv = (a * b).sum(-1)
    if c is None:
        return (u * v - uv) / perm(k, 2)
    if c.shape != a.shape or k < 3:
        raise ValueError("three aligned groups required")
    w = c.sum(-1)
    return (
        u * v * w
        - uv * w
        - (a * c).sum(-1) * v
        - (b * c).sum(-1) * u
        + 2 * (a * b * c).sum(-1)
    ) / perm(k, 3)


@dataclass(frozen=True)
class Moment:
    total: float
    centered: float


def product_mean(left, right, block=32):
    """Compute averaged second moments, centering each individual product.

    Each factor has shape patient by channel by transformation. The same
    channel and transform are used in the two sides of a given moment.
    Channel draws across factors are without replacement. Transform draws
    within each chosen channel are independent with replacement.
    """
    if len(left) != len(right) or len(left) not in (1, 2, 3) or block < 1:
        raise ValueError("need 1 to 3 paired inputs and positive blocking")
    pairs = list(zip(left, right, strict=True))
    shape = left[0].shape[:2]
    if any(
        x.ndim != 3
        or x.shape != y.shape
        or x.shape[:2] != shape
        or not x.shape[2]
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        for x, y in pairs
    ):
        raise ValueError("inconsistent measurement arrays")
    n, k = shape
    if k < len(pairs) or n < 2:
        raise ValueError("insufficient channels or evaluation patients")
    total = float(distinct(*[(x * y).mean(2) for x, y in pairs]).mean())
    if len(left) == 1:
        center = (left[0].mean(0) * right[0].mean(0)).mean()
    else:
        center = 0.0
        for start in range(0, n, block):
            pieces = [
                np.einsum("ikd,jkd->ijk", x[start : start + block], y) / x.shape[2]
                for x, y in pairs
            ]
            center += distinct(*pieces).sum() / n**2
    return Moment(total, float(total - center))


def independent(left, right):
    """Replace cross-channel dependence by independent draws of patients.

    This keeps the pairing between measured and predicted factors within
    each channel, all marginal error distributions and the same channel exclusions.
    """
    raw = distinct(*[(x * y).mean((0, 2)) for x, y in zip(left, right, strict=True)])
    shift = distinct(
        *[(x.mean(0) * y.mean(0)).mean(1) for x, y in zip(left, right, strict=True)]
    )
    return Moment(float(raw), float(raw - shift))


def gain(tt, pp, tp):
    if not tt.centered > 1.0e-12:
        raise ValueError("no measurement variation")
    return float((2 * tp.centered - pp.centered) / tt.centered)


def evaluate(actual, predicted):
    results = {}
    for name, summary in (("observed", product_mean), ("independent", independent)):
        tt = summary(actual, actual)
        pp = summary(predicted, predicted)
        tp = summary(actual, predicted)
        results[name] = gain(tt, pp, tp)
        results[name + "_signal"] = tt.centered
        results[name + "_spread"] = pp.centered
        results[name + "_cross"] = tp.centered
    return results
