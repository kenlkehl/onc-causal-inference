"""Optional averaging over context and column orders.

The case ID only establishes a reproducible ordering before independent
permutations. It is never passed as a model feature. The query rows,
assignments and responses play no role in this ordering.
"""

import hashlib
from dataclasses import replace

import numpy as np

from . import network


def order(keys):
    if (
        not len(keys)
        or any(not isinstance(item, str) or not item.strip() for item in keys)
        or len(set(keys)) != len(keys)
    ):
        raise ValueError("need unique nonempty context identifiers")
    return np.asarray(
        sorted(range(len(keys)), key=lambda j: hashlib.sha256(keys[j].encode()).digest())
    )


def prepare(data, ids):
    n = len(data["treatment"])
    if ids is None or len(ids) != n:
        raise ValueError("stable context identifiers are required for order averaging")
    permutation = order(ids)
    updated = data.copy()
    for key in ("x", "notes", "streams", "series", "treatment", "y", "event"):
        values = data.get(key)
        if values is None:
            continue
        if len(values) != n:
            raise ValueError("unaligned context arrays")
        updated[key] = [values[j] for j in permutation]
    return updated


def columns(study):
    # Reorder only within declared blocks. Preserve original relative
    # order for identical context columns. Do not break ties using query
    # data, even when the corresponding values differ in the target site.
    cut = study.x.shape[1] - study.embedded
    result = []
    duplicates = 0
    for start, stop in [(0, cut), (cut, study.x.shape[1])]:
        tags = []
        for k in range(start, stop):
            values = np.array(study.x[:, k], dtype="<f8", copy=True)
            values[np.isnan(values)] = np.nan
            values[values == 0] = 0.0
            tags.append(hashlib.sha256(values.tobytes()).digest())
        result.extend(j + start for j in sorted(range(len(tags)), key=tags.__getitem__))
        duplicates += len(tags) - len(set(tags))
    return np.asarray(result, dtype=int), duplicates


def permute(s, canonical, index, seed=1681007):
    """Pure permutation. No resampling or change in query order."""
    rng = np.random.default_rng([seed, index])
    ix = rng.permutation(s.n)
    cut = len(canonical) - s.embedded
    k = np.r_[rng.permutation(canonical[:cut]), rng.permutation(canonical[cut:])]
    return replace(
        s,
        x=s.x[np.ix_(ix, k)],
        a=s.a[ix],
        y=s.y[ix],
        event=None if s.event is None else s.event[ix],
        query=s.query[:, k],
    )


def average(s, model, repeats, *, diagnostics=False):
    if (
        isinstance(repeats, bool)
        or not isinstance(repeats, (int, np.integer))
        or not 2 <= repeats <= 128
    ):
        raise ValueError("specify 2 to 128 orders")
    canonical, tied = columns(s)
    estimates = [
        network.predict(permute(s, canonical, j), model, diagnostics=diagnostics)
        for j in range(repeats)
    ]
    p = np.stack([a["mu0"] for a in estimates])
    q = np.stack([a["mu1"] for a in estimates])
    mu0 = p.mean(0)
    mu1 = q.mean(0)
    effect = mu1 - mu0
    result = {"mu0": mu0, "mu1": mu1, "cate": effect, "ate": float(effect.mean())}
    if diagnostics:
        spread = (q - p).std(0, ddof=1)
        result.update(
            order_repeats=repeats,
            order_mu0_sd=p.std(0, ddof=1),
            order_mu1_sd=q.std(0, ddof=1),
            order_cate_sd=spread,
            order_cate_min=(q - p).min(0),
            order_cate_max=(q - p).max(0),
            tied_context_columns=tied,
            order_cate_rms_sd=float(np.sqrt(np.mean(spread**2))),
            order_cate_max_sd=float(spread.max()),
            order_ate_sd=float((q - p).mean(1).std(ddof=1)),
            weights=np.mean([a["weights"] for a in estimates], axis=0),
            order=estimates[0]["order"],
            scanned_by_order=[a["scanned"] for a in estimates],
        )
    return result
