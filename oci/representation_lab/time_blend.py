"""Compare two study fits with a single pass over pretreatment histories."""

from dataclasses import replace

import numpy as np

from oci.estimator_lab import arrangement, network

from . import curve_mixer


def weight(value):
    if value == "adaptive":
        return value
    try:
        w = float(value)
    except (TypeError, ValueError):
        raise ValueError("expected adaptive or a probability") from None
    if isinstance(value, bool) or not 0.0 <= w <= 1.0:
        raise ValueError("expected a weight between 0 and 1")
    return w


def split(study, info):
    """Remove exactly the added time block, retaining other modalities and order.

    A text timeline follows the attention reader and precedes optional vector
    streams. A separately supplied measurement timeline follows the series
    encoder. In both cases the trailing embedding must stay at the end.
    """
    part = info["time_features"]
    width = part["columns"]
    source = part["source"]
    end = study.x.shape[1] - study.embedded
    if source == "notes":
        if "series_columns" in info:
            raise ValueError("ambiguous measurement source")
        end -= info.get("temporal_columns", 0)
    elif source != "series" or "series_columns" not in info:
        raise ValueError("expected inferred measurements or a supplied series")
    if (
        width < 0
        or width != 4 * part["channels"]
        or end <= width
        or end > study.x.shape[1] - study.embedded
    ):
        raise ValueError("invalid time block")
    if width == 0:
        return study, study.x[:, :0]
    start = end - width
    reduced = replace(
        study,
        x=np.delete(study.x, np.s_[start:end], axis=1),
        query=np.delete(study.query, np.s_[start:end], axis=1),
    )
    return reduced, study.x[:, start:end]


def _orders(study, count):
    if count is None:
        return [study], None
    if (
        isinstance(count, bool)
        or not isinstance(count, (int, np.integer))
        or not 2 <= count <= 128
    ):
        raise ValueError("specify 2 to 128 orders")
    canon, tied = arrangement.columns(study)
    # Do not materialize 128 permutations of a potentially large study.
    return (arrangement.permute(study, canon, j) for j in range(count)), tied


def _fit(s, model, count):
    arranged, tied = _orders(s, count)
    results = []
    for one in arranged:
        fit = network.predict(one, model)
        results.append(np.column_stack([fit["mu0"], fit["mu1"]]))
    return np.stack(results), tied


def summarize(values):
    result = values.mean(0)
    tau = result[:, 1] - result[:, 0]
    return {
        "mu0": result[:, 0],
        "mu1": result[:, 1],
        "cate": tau,
        "ate": float(tau.mean()),
    }


def predict(estimator, *, time_weight, order_repeats=None, context_ids=None, **inputs):
    """Use two complete arm fits, with the same factual observations in each.

    Numeric encoding happens exactly once. Summaries of disagreement are
    sensitivity diagnostics, with no sampling uncertainty interpretation.
    """
    method = weight(time_weight)
    if order_repeats is not None:
        inputs = arrangement.prepare(inputs, context_ids)
    elif context_ids is not None:
        raise ValueError("context IDs are used only for order averaging")
    full, info = estimator.study(**inputs)
    if "time_features" not in info:
        raise ValueError("time weighting requires an attached timeline reader")
    base, z = split(full, info)
    if not z.shape[1]:
        w = 0.0
    elif method == "adaptive":
        w = curve_mixer.Support.fit(base.x, z).weight(base)
    else:
        w = method
    first, t0 = _fit(base, estimator.model, order_repeats)
    second, t1 = (
        (first, t0) if not z.shape[1] else _fit(full, estimator.model, order_repeats)
    )
    combined = (1.0 - w) * first + w * second
    out = summarize(combined)
    left, right = summarize(first), summarize(second)
    contrast = right["cate"] - left["cate"]
    detail = {
        "requested": method,
        "applied": float(w),
        "base_ate": left["ate"],
        "with_trajectories_ate": right["ate"],
        "cate_rms_change": float(np.sqrt(np.mean(contrast**2))),
        "cate_max_absolute_change": float(np.abs(contrast).max()),
    }
    out.update(info)
    out["time_weight"] = detail
    out["context_by_arm"] = [int((base.a == j).sum()) for j in (0, 1)]
    if order_repeats is not None:
        detail["tied_base_columns"] = t0
        effect = combined[:, :, 1] - combined[:, :, 0]
        spread = effect.std(0, ddof=1)
        out.update(
            order_repeats=order_repeats,
            tied_context_columns=t1,
            order_mu0_sd=combined[:, :, 0].std(0, ddof=1),
            order_mu1_sd=combined[:, :, 1].std(0, ddof=1),
            order_cate_sd=spread,
            order_cate_min=effect.min(0),
            order_cate_max=effect.max(0),
            order_cate_rms_sd=float(np.sqrt(np.mean(spread**2))),
            order_cate_max_sd=float(spread.max()),
            order_ate_sd=float(effect.mean(1).std(ddof=1)),
        )
    return out
