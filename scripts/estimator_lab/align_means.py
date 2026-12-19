"""Population mean calibration for a fixed two-arm predictor.

The target is conditional on the observations of the query patients. Fit
a shared arm offset on the original study alone. This can still be biased
under poor overlap, covariate shift or unobserved confounding.
"""

from dataclasses import replace

import numpy as np

from oci.estimator_lab import adaptive, network
from oci.estimator_lab.adjustment import crossfit


def location(training, desired, upper=None):
    """Euclidean projection onto a given mean with optional box constraints.

    Returns the additive shift, to be applied before clipping to the box.
    The two arm-specific constraints are solved independently.
    """
    training = np.asarray(training, dtype=np.float64)
    desired = np.asarray(desired, dtype=np.float64)
    if (
        training.ndim != 2
        or training.shape[1] != 2
        or not len(training)
        or desired.shape != (2,)
        or not np.isfinite(training).all()
        or not np.isfinite(desired).all()
    ):
        raise ValueError("expected two finite outcome means")
    if upper is None:
        return desired - training.mean(0)
    if not np.isfinite(upper) or upper <= 0 or training.min() < 0.0 or training.max() > upper:
        raise ValueError("invalid bounded means")
    target = desired.clip(0.0, upper)
    low = np.full(2, -upper)
    high = np.full(2, upper)
    for _ in range(45):
        offset = (low + high) / 2.0
        value = (training + offset).clip(0.0, upper).mean(0)
        low = np.where(value < target, offset, low)
        high = np.where(value >= target, offset, high)
    offset = (low + high) / 2.0
    # Use a deterministic extension for the extreme targets.
    return np.where(target == 0.0, -upper, np.where(target == upper, upper, offset))


def align(study, reference, prediction, desired, *, strength=1.0):
    if (
        not 0 <= strength <= 1
        or reference.shape != (study.n, 2)
        or prediction.shape != (len(study.query), 2)
    ):
        raise ValueError("invalid calibration arguments")
    upper = None if study.outcome == "continuous" else study.unit
    # Move the reference target, rather than scaling a shift calculated
    # after saturation. This gives the exact mean even near the bounds.
    if upper is not None:
        desired = np.clip(desired, 0.0, upper)
    desired = (1 - strength) * reference.mean(0) + strength * desired
    delta = location(reference, desired, upper)
    values = prediction + delta
    return values if upper is None else values.clip(0.0, upper)


def estimates(study, model):
    """Use observed assignment and outcomes on the same context as the reader."""
    expanded = replace(study, query=np.vstack([study.x, study.query]))
    b = adaptive.candidates(expanded)
    if not all(b.support):
        raise ValueError("unsupported survival horizon")
    weights = network.channel_weights(b.features, model)
    values = network.combine(expanded, b, weights)
    context, base = values[: study.n], values[study.n :]
    # Same preliminary outcome model as the frozen predictor. Only the
    # arm levels change. No contrast or endpoint labels from a query patient.
    y, support, _ = adaptive._signal(study)
    if not all(support):
        raise ValueError("unsupported survival horizon")
    nuisance = crossfit(study, y)
    desired = nuisance.target * study.unit
    offsets = desired - context.mean(0)
    diagnostics = {
        "shift0": offsets[0],
        "shift1": offsets[1],
        "estimate0": desired[0],
        "estimate1": desired[1],
        "low_support": np.mean((nuisance.assignment < 0.08) | (nuisance.assignment > 0.92)),
        "outside": bool(
            study.outcome != "continuous" and (desired.min() < 0 or desired.max() > study.unit)
        ),
    }
    return {
        "locked": base,
        "aligned": align(study, context, base, desired),
        "half": align(study, context, base, desired, strength=0.5),
    }, diagnostics
