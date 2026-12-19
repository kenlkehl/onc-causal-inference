"""Independent level and shape corrections on the same observed study.

All arguments at inference are observed measurements, factual assignments
and outcomes, the model parameters and the compute device. No simulator,
study labels or known treatment effects enter this module.
"""

from dataclasses import replace

import numpy as np

from oci.estimator_lab import adaptive, network
from oci.representation_lab import directional, guided, joint_balance

from .align_means import align

METHODS = (
    "reference",
    "higher",
    "direction",
    "pair_half",
    "joint_half",
    "joint",
    "combined",
)


def baseline(study, model):
    # Include all context predictions for arm-level recalibration. The
    # original treatment estimator still uses its own context anchors.
    expanded = replace(study, query=np.vstack([study.x, study.query]))
    bank = adaptive.candidates(expanded)
    if not all(bank.support):
        raise ValueError("insufficient follow-up")
    w = network.channel_weights(bank.features, model)
    ref = network.combine(expanded, bank, w)
    anchor = network.combine(expanded, replace(bank, output=bank.anchors), w)
    ids = np.linspace(0, study.n - 1, len(anchor), dtype=int)
    np.testing.assert_allclose(anchor, ref[ids], atol=1e-6, rtol=1e-6)
    return ref, ids


def redirect(study, reference, ids, forecast, amount):
    if not 0 <= amount <= 1.0 + 1e-9 or len(forecast.delta) != len(reference):
        raise ValueError("invalid contrast")
    if not amount or not forecast.size:
        return reference
    # Keep the same projection coefficients and clipping constraints as
    # the development comparison. Context rows outside the anchors are
    # used later only when shifting average levels.
    base = np.vstack([reference[ids], reference])
    signal = forecast.delta * study.unit
    proposed = np.r_[signal[ids], signal]
    _, update, _ = directional.changes(base[:, 1] - base[:, 0], proposed, len(ids))
    upper = None if study.outcome == "continuous" else study.unit
    return guided.recenter(base, amount * update, len(ids), upper=upper)[len(ids) :]


def compose(study, reference, ids, orders, pair, joint):
    n = study.n
    all_terms, mass, post = directional.evidence(orders)
    high = float(mass * post[2]) if orders[-1].size else 0.0
    changed = redirect(study, reference, ids, all_terms, mass)
    third = redirect(study, reference, ids, orders[-1], high)

    def shift(pred, target, strength=0.5):
        return align(study, pred[:n], pred[n:], target, strength=strength)

    y = {
        "reference": reference[n:],
        "higher": third[n:],
        "direction": changed[n:],
        "pair_half": shift(reference, pair),
        "joint_half": shift(reference, joint),
        "joint": shift(reference, joint, 1.0),
        "combined": shift(changed, joint),
    }
    meta = {
        "mass": mass,
        "triple_mass": high,
        "ref_level": reference[:n].mean(0).tolist(),
        "pair_level": pair.tolist(),
        "joint_level": joint.tolist(),
        "direction_level": changed[:n].mean(0).tolist(),
    }
    if tuple(y) != METHODS or any(
        v.shape != (len(study.query), 2) or not np.isfinite(v).all() for v in y.values()
    ):
        raise ArithmeticError("invalid forecasts")
    return y, meta


def estimate(study, model, *, device="cpu"):
    reference, ids = baseline(study, model)
    products = directional.product_orders(study, device=device)
    fits = joint_balance.estimate(study, device=device)
    return compose(
        study,
        reference,
        ids,
        products,
        fits["pair"].levels["balance"],
        fits["refit_more"].levels["balance"],
    )
