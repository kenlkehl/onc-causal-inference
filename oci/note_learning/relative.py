"""Response learning by factual comparisons between patients in the same arm.

These scores require assignment by independent fair coins. Do not apply to
an observational deployment study. No cohort identity enters the encoder.
"""

import numpy as np
import torch


def packs(order, cohort, patients, *, seed):
    """Randomize patients within each site before seeing their chart lengths."""
    order, cohort = np.asarray(order), np.asarray(cohort)
    if (
        patients < 3
        or order.ndim != 1
        or order.dtype.kind not in "iu"
        or len(order) < 2
        or len(np.unique(order)) != len(order)
        or cohort.ndim != 1
        or order.min() < 0
        or order.max() >= len(cohort)
    ):
        raise ValueError("need unique rows, valid cohorts and batch size >=3")
    rng = np.random.default_rng(seed)
    parts = []
    for site in np.unique(cohort[order]):
        rows = order[cohort[order] == site]
        if len(rows) < 2:
            raise ValueError("two patients per cohort required")
        k = (len(rows) + patients - 1) // patients
        parts.extend(np.array_split(rng.permutation(rows), k))
    rng.shuffle(parts)
    return parts


def variation(output, targets):
    """Componentwise change in squared error for within-population deviations."""
    n = len(output)
    if output.shape != targets.shape or output.ndim != 3 or output.size(1) != 2 or n < 2:
        raise ValueError("aligned midpoint and contrast working targets required")
    centered = output - output.mean(0)
    dev = targets - targets.mean(0)
    return (centered.square() - 2 * centered * dev).sum(0).mean(-1) / (n - 1)


def paired_arms(output, targets, assigned):
    """All ordered pairs with the same treatment, in linear time.

    The probability of any specific arm for a pair is 1/4. Dividing
    by n(n-1) after summing squared differences over both arms gives
    an unbiased change in variance for the midpoint plus 1/4 of that
    for the contrast. No dependence on an arm having two observations.
    """
    n = len(output)
    if (
        n < 2
        or output.shape != targets.shape
        or output.ndim != 3
        or output.size(1) != 2
        or assigned.shape != targets[:, 0].shape
    ):
        raise ValueError("aligned randomized observations required")
    y = targets[:, 0]
    m, d = output.unbind(dim=1)
    score = 0.0
    for arm in (0, 1):
        mask = (assigned == arm).to(y.dtype)
        count = mask.sum(0)
        p = m + (arm - 0.5) * d
        # Sum over ordered pairs equals twice the number in the arm
        # times the sum of centered products.
        mu = (p * mask).sum(0) / count.clamp_min(1.0)
        avg = (y * mask).sum(0) / count.clamp_min(1.0)
        diff = (p - mu) * mask
        score = score + (count * (diff.square() - 2 * diff * (y - avg)).sum(0)).mean()
    return 2 * score / (n * (n - 1))


def within_risk(output, targets, cohort):
    """Validation statistic for one randomized study repeated across cohorts."""
    if len(output) != len(cohort):
        raise ValueError("need one cohort per validation patient")
    sums = output.new_zeros(2)
    ids = np.asarray(cohort)
    for group in np.unique(ids):
        subset = torch.as_tensor(np.flatnonzero(ids == group), device=output.device)
        sums = sums + len(subset) * variation(
            output.index_select(0, subset), targets.index_select(0, subset)
        )
    return sums / len(output)
