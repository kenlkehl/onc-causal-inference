"""Compare the fixed hybrid to a new search for unusual benefit or harm.

Only factual observations enter predict(). The fitted mean response under
each treatment is preserved on a fixed set of study rows, before scoring
any additional patients.
"""

from dataclasses import replace

import numpy as np

from oci.estimator_lab import adaptive, adjustment, network

from . import risk_shape, thresholds

METHODS = ("reference", "common", "partition", "half", "guarded")


def forecasts(baseline, result, n, bounded):
    """Keep the prognostic component and change only the spread of benefit."""
    if (
        baseline.ndim != 2
        or baseline.shape != (len(result.change), 2)
        or not np.isfinite(baseline).all()
        or not 0 < n < len(baseline)
    ):
        raise ValueError("expected predictions for anchors followed by new patients")
    target = baseline[:n].mean(axis=0)
    mean = baseline.mean(axis=1)
    effect = target[1] - target[0]

    def constrain(t):
        if bounded:
            return risk_shape.bind(mean, t, n, target)
        delta = t - t[:n].mean() + effect
        return mean[:, None] + delta[:, None] * np.array([-0.5, 0.5])

    inclusive = constrain(result.change)
    mass = result.probabilities[1:].sum()
    weight = float(np.clip((mass - 0.8) / 0.2, 0, 1))
    out = {
        "reference": baseline,
        "common": constrain(np.zeros(len(mean))),
        "partition": inclusive,
        "half": 0.5 * (inclusive + baseline),
        "guarded": weight * inclusive + (1 - weight) * baseline,
    }
    for m in out.values():
        if not np.allclose(m[:n].mean(0), target, rtol=1.0e-9, atol=1.0e-10):
            raise ArithmeticError("lost an anchor arm mean")
    return {k: v[n:] for k, v in out.items()}, weight


def predict(study, model, *, device="cpu", size=65536):
    """Use the frozen estimator on the original features for every comparison."""
    if (
        str(model["format"]) != "arm_mixer_v2"
        or tuple(model["names"]) != adaptive.NAMES
    ):
        raise ValueError("expected the hybrid regression weights")
    bank = adaptive.candidates(study)
    if not all(bank.support):
        raise ValueError("insufficient follow-up")
    w = network.channel_weights(bank.features, model)
    extended = replace(bank, output=np.concatenate((bank.anchors, bank.output), axis=0))
    n = len(bank.anchors)
    raw = network.combine(study, extended, w) / study.unit
    if not np.allclose(
        raw[n:] * study.unit,
        network.combine(study, bank, w),
        rtol=1.0e-10,
        atol=1.0e-11,
    ):
        raise ArithmeticError("hybrid predictions changed")
    h, _, _ = adaptive._signal(study)
    adj = adjustment.crossfit(study, h)
    anchor_ids = np.linspace(0, study.n - 1, n, dtype=int)
    q = np.vstack((study.x[anchor_ids], study.query))
    res = thresholds.scan(
        study.x,
        q,
        study.a,
        adj.r,
        adj.u,
        max(1.0e-6, h.std()),
        device=device,
        size=size,
    )
    outputs, weight = forecasts(raw, res, n, study.outcome != "continuous")
    return {k: v * study.unit for k, v in outputs.items()}, {
        "columns": res.columns,
        "scanned": res.contrast_count,
        "weight": weight,
        **{f"probability{i}": float(v) for i, v in enumerate(res.probabilities)},
    }
