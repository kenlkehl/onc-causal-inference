"""Smooth shrinkage of unsupported differences *between* patients.

A working scale from the number treated, the number of controls and
the variance of a candidate's predictions. A context-only prior feature,
never a p-value for a selected regression.
"""

import numpy as np

RULES = ("free", "informed", "soft4", "soft2")


def diagnostics(x):
    """Shape (...,120) with the statistics of the 14-candidate engine.

    Offsets are part of the versioned interface. Estimate overlap from the
    treatment residual and a noise scale from the held-out response residual.
    Both are bounded to avoid treating nuisance overfit as evidence.
    """
    if x.shape[-1] != 120 or not np.isfinite(x).all():
        raise ValueError("expected v2 candidate statistics")
    count = np.exp(x[..., 7]) * (1.0 - x[..., 6])
    information = count * np.clip(1.0 - x[..., 16], 0.08, 1.0)
    variance = np.clip(1.0 - x[..., 17], 0.10, 1.4)
    size = information / variance
    mag = x[..., 76:90]
    shape = np.sqrt(size)[..., None] * mag
    bar = np.sqrt(2.0 * np.logaddexp(0.0, x[..., 4]))
    return shape, bar


def attenuation(features, scale=1.0, power=4.0, *, residual=False, overlap=False, wide=False):
    """Keep common effects, change only patient-level deviations.

    A value of zero for scale disables the regularizer. The limiting
    common response can still vary on an absolute risk difference scale.
    """
    scale = np.asarray(scale, dtype=float)
    if (
        scale.shape not in [(), (3,)]
        or not np.isfinite(scale).all()
        or np.any(scale < 0)
        or not 0 < power <= 8
    ):
        raise ValueError("invalid shrinkage")
    z, bar = diagnostics(features)
    if scale.shape == (3,):
        flags = features[..., :3]
        if not np.isin(flags, [0, 1]).all() or not np.all(flags.sum(-1) == 1):
            raise ValueError("expected endpoint indicators")
        scale = flags @ scale
    if overlap:
        # Normalized deficit relative to a balanced randomized design.
        # In population, 1 - 4 E[e(X)(1-e(X))] = E[(2e(X)-1)^2].
        # Cross-fitted propensity error overstates the residual variance.
        rate = features[..., 6]
        fraction = 4.0 * rate * (1.0 - rate) * np.clip(1.0 - features[..., 16], 0.0, 1.0)
        scale = scale * np.sqrt(np.clip(1.0 - fraction, 0.0, 1.0))
    if wide:
        # Restrict to studies with more columns than estimated treatment
        # information. This heuristic estimates a scale, not a rank or test.
        rate = features[..., 6]
        count = np.exp(features[..., 7]) * (1.0 - rate)
        effective = count * np.clip(1.0 - features[..., 16], 0.08, 1.0)
        fraction = effective / np.exp(features[..., 4])
        scale = scale * np.sqrt(np.clip(1.0 - fraction, 0.0, 1.0))
    evidence = (z / bar[..., None]) ** power
    penalty = np.asarray(scale**power)[..., None]
    q = np.divide(evidence, penalty + evidence, out=np.ones_like(evidence), where=penalty > 0)
    if residual:
        # Large dispersion in the residual learner can be a second
        # reason to preserve variation. This does not test agreement
        # of the signs and provides no guarantee of a true effect.
        q = 1.0 - (1.0 - q) * (1.0 - q[..., 8:9])
    multiplier = np.ones_like(z)
    idx = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13]
    multiplier[..., idx] = q[..., idx]
    return multiplier


def transform(features, rule="free"):
    """Use the same preprocessing in the fitting and application code."""
    x = np.asarray(features)
    if rule == "free":
        return x, None
    if rule not in RULES:
        raise ValueError("unknown shrinkage rule")
    z, bar = diagnostics(x)
    ratio = z / bar[..., None]
    idx = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13]
    augmented = np.concatenate((x, np.log1p(ratio[..., idx]), np.log1p(z[..., idx])), axis=-1)
    if rule == "informed":
        return augmented, None
    # Preserve the common coefficient and the constant-effect candidates.
    # Redistribute only the channel for variation around each study mean.
    # Weights of all four channels remain normalized.
    power = 4.0 if rule == "soft4" else 2.0
    return augmented, attenuation(x, power=power)


def apply(weights, multiplier):
    if multiplier is None:
        return weights
    w = weights.copy()
    d = w[3] * (1.0 - multiplier)
    w[3] -= d
    w[3, 2] += d.sum()
    return w
