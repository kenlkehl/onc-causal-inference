"""Context-only screens for limited support across measurement and text features.

A warning describes the observed data. No finite set of empty-cell tests
can distinguish a structural zero from arbitrarily small positive assignment.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np


def _groups(cache, n, nq, *, min_group):
    """Repeated token presence/absence without consulting assignments or query DF.

    Merge equal context predicates. Require agreement on the query row when
    the context alone cannot distinguish two predicates.
    """
    if cache is None or cache.ctx_csr is None:
        return []
    ctx = cache.ctx_csr.all_log_tf.tocsc()
    q = cache.q_csr.all_log_tf.tocsc() if cache.q_csr is not None else None
    observed = (
        np.diff(q.tocsr().indptr) > 0 if q is not None else np.zeros(nq, dtype=bool)
    )
    counts = np.diff(ctx.indptr)
    use = np.flatnonzero((counts >= min_group) & (n - counts >= min_group))
    groups = {}
    # Bound the size before expanding patient indicators. Choose common
    # tokens first, with the context vocabulary as a stable tie breaker.
    order = use[np.argsort(np.abs(counts[use] - n / 2), kind="stable")]
    for j in order[:1536]:
        tr = np.zeros(n, dtype=bool)
        qr = np.zeros(nq, dtype=bool)
        tr[ctx.indices[ctx.indptr[j] : ctx.indptr[j + 1]]] = True
        if q is not None:
            qr[q.indices[q.indptr[j] : q.indptr[j + 1]]] = True
        for cg, eg in ((tr, qr), (~tr, ~qr)):
            tag = np.packbits(cg).tobytes()
            if tag in groups:
                # A missing or contradictory synonym is evidence of
                # uncertainty when the context predicates coincide.
                groups[tag][2][:] |= groups[tag][1] != eg
                groups[tag][1][:] &= eg
            elif len(groups) < 256:
                groups[tag] = (cg, eg.copy(), ~observed)
    return list(groups.values())


def _axes(study, cache):
    """Pool available measurements including latest and median time-series values."""
    if study.X_manual_ctx is not None:
        for i in range(study.d_manual):
            yield "manual", study.X_manual_ctx[:, i], study.X_manual_q[:, i]
    if cache is None or cache.ctx_parsed is None or cache.q_parsed is None:
        return
    for attr, idx in (("ts_val_stats", (0, 16)), ("text_num_val_stats", (0, 12))):
        ctx = [getattr(p, attr) for p in cache.ctx_parsed]
        query = [getattr(p, attr) for p in cache.q_parsed]
        from collections import Counter

        count = Counter(k for row in ctx for k in row)
        for name in sorted(count):
            if count[name] < max(16, 0.05 * len(ctx)):
                continue
            for j in idx:
                yield (
                    attr,
                    np.array([row[name][j] if name in row else np.nan for row in ctx]),
                    np.array(
                        [row[name][j] if name in row else np.nan for row in query]
                    ),
                )


def _rank_key(x):
    # Sorting by context coverage and a sign-invariant rank key avoids
    # making a resource cap depend on how manual columns were arranged.
    keep = np.isfinite(x)
    _, inverse = np.unique(x[keep], return_inverse=True)
    rank = np.zeros(len(x), dtype=np.int64)
    rank[keep] = inverse + 1
    reverse = rank.copy()
    reverse[keep] = inverse.max() - inverse + 1
    key = min(rank.tobytes(), reverse.tobytes())
    return -int(keep.sum()), hashlib.sha256(key).digest()


def _measurements(study, cache):
    measurements = []
    for source, x, xq in _axes(study, cache):
        x, xq = np.asarray(x, dtype=float), np.asarray(xq, dtype=float)
        finite = x[np.isfinite(x)]
        if len(finite) > 1 and np.min(finite) < np.max(finite):
            measurements.append((_rank_key(x), source, x, xq))
    measurements.sort(key=lambda r: r[0])
    end = min(64, len(measurements))
    while (
        0 < end < len(measurements) and measurements[end - 1][0] == measurements[end][0]
    ):
        end -= 1
    return measurements[:end]


def _scan(
    groups,
    axes,
    assignment,
    n_query,
    *,
    floor=0.08,
    level=0.05,
    unknown=None,
    e_oof=None,
):
    """Familywise bound for empty prefixes under independent assignments.

    Given all covariates, each label-free patient order and direction is fixed.
    With P(A=a|X)>=floor, Pr(no a among the first k) <= (1-floor)**k.
    An adaptive cut with at least k rows implies that same empty prefix.
    Equal measurements are never split. Bonferroni counts both arm choices,
    both directions and all group/axis combinations. This bound is only for
    this screen and tests the specified floor, not exact zero.
    """
    n = len(assignment)
    warn = np.zeros(n_query, dtype=bool)
    if unknown is None:
        unknown = np.zeros(n_query, dtype=bool)
    possible = np.zeros(n_query, dtype=bool)
    hit_rows = np.zeros(n, dtype=bool)
    family = 2 * len(groups) * (1 + 2 * len(axes))
    result = {
        "active": bool(family),
        "tests": family,
        "floor": floor,
        "level": level,
        "hard": False,
        "hits": 0,
        "localized_rows": 0,
        "ambiguous_rows": 0,
        "query_localized": warn.tolist(),
        "query_ambiguous": possible.tolist(),
    }
    if not family:
        return result, warn
    min_run = math.ceil(math.log(level / family) / math.log1p(-floor))
    result.update(min_run=min_run, n_groups=len(groups), n_measurements=len(axes))
    if min_run > max(np.count_nonzero(g[0]) for g in groups):
        return result, warn
    # Each group is fixed by context covariates only, never by treatment.
    masks = np.column_stack([g[0] for g in groups])
    best = None

    def record(index, rows, query, missing, source):
        nonlocal best
        size = int(rows.sum())
        if size < min_run:
            return
        result["hits"] += 1
        hit_rows[rows] = True
        g = groups[index]
        uncertain = g[2] if len(g) > 2 else unknown
        warn[:] |= g[1] & query & ~uncertain
        # Retain the measurement constraint even if only an unrelated
        # topic is documented. Never impute the missing topic for support.
        possible[:] |= uncertain & query
        if best is None or size > best["n_cell"]:
            best = {
                "n_cell": size,
                "missing_arm": int(missing),
                "measurement": source,
                "mean_e_oof": None if e_oof is None else float(np.mean(e_oof[rows])),
                "family_bound": float(family * math.exp(size * math.log1p(-floor))),
            }

    for arm in (0, 1):
        empty = ~np.any(masks[assignment == arm], axis=0)
        for g in np.flatnonzero(empty):
            record(g, masks[:, g], True, arm, "univariate")
    for _, source, x, xq in axes:
        finite = np.flatnonzero(np.isfinite(x))
        order = finite[np.argsort(x[finite], kind="stable")]
        for sign in (1, -1):
            ids = order if sign == 1 else order[::-1]
            eligible = masks[ids]
            cum = np.cumsum(eligible, axis=0, dtype=np.int32)
            for arm in (0, 1):
                bad = eligible & (assignment[ids, None] == arm)
                first = bad.argmax(axis=0)
                first[~bad.any(axis=0)] = len(ids)
                upper = cum[np.maximum(first - 1, 0), np.arange(len(groups))]
                # Check the complete tied set at the first opposite-arm value.
                for j in np.flatnonzero(upper >= min_run):
                    keep = masks[:, j] & np.isfinite(x)
                    if first[j] < len(ids):
                        keep &= sign * x < sign * x[ids[first[j]]]
                    if int(keep.sum()) < min_run:
                        continue
                    last = np.max(sign * x[keep])
                    record(j, keep, np.isfinite(xq) & (sign * xq <= last), arm, source)
    n_hits = int(hit_rows.sum())
    result.update(
        context_rows=n_hits, hard=bool(n_hits and n_hits >= 0.04 * n), strongest=best
    )
    possible &= ~warn
    result["localized_rows"] = int(warn.sum())
    result["ambiguous_rows"] = int(possible.sum())
    result["query_ambiguous"] = possible.tolist()
    result["query_localized"] = warn.tolist()
    return result, warn


def _factor_groups(z, zq, ctx_present, q_present, *, min_group):
    """Split each observed factor at its maximum between-group variance.

    The cut uses only rows observed on that specific axis. Rounding groups
    recurrence patterns which differ only through numerical noise.
    """
    groups = []
    if z.shape != ctx_present.shape or zq.shape != q_present.shape:
        raise ValueError("Require row-by-axis observation masks")
    for x, xq, present, known in zip(
        z.T, zq.T, ctx_present.T, q_present.T, strict=True
    ):
        x = np.round(x, 8)
        xq = np.round(xq, 8)
        v = np.sort(x[present])
        n = len(v)
        cuts = np.flatnonzero(v[:-1] < v[1:]) + 1
        cuts = cuts[(cuts >= min_group) & (n - cuts >= min_group)]
        if not len(cuts):
            continue
        cs = np.cumsum(v - np.mean(v))[cuts - 1]
        power = cs**2 / (cuts * (n - cuts))
        chosen = cuts[np.isclose(power, power.max(), rtol=1e-10, atol=1e-12)]
        # Keep both tails for every maximizing split. The family size in
        # _scan includes all of them, also when the split is tied.
        for k in chosen:
            split = (v[k - 1] + v[k]) / 2
            for low in (False, True):
                groups.append(
                    (
                        present & ((x <= split) == low),
                        known & ((xq <= split) == low),
                        ~known,
                    )
                )
    return groups


def joint_assignment_screen(study, cache, *, e_oof=None):
    """Screen raw terms and recurrent-phrase axes in separate test families."""
    from .phrase_factors import fit_sentence_factors, sentence_set

    n = study.n_ctx
    m = max(12, math.ceil(0.025 * n))
    groups = _groups(cache, n, study.n_q, min_group=m)
    latent = []
    if study.histories_ctx is not None:
        train = list(map(sentence_set, study.histories_ctx))
        evaluation = list(map(sentence_set, study.histories_q))
        z, zq, present, known = fit_sentence_factors(
            train, evaluation, return_known=True, axis_known=True
        )
        latent = _factor_groups(z, zq, present, known, min_group=m)
    axes = _measurements(study, cache) if groups or latent else []
    level = 0.025 if groups and latent else 0.05
    lexical, w1 = _scan(groups, axes, study.A_ctx, study.n_q, level=level, e_oof=e_oof)
    factors, w2 = _scan(latent, axes, study.A_ctx, study.n_q, level=level, e_oof=e_oof)
    # A possible match is useful for manual review, but does not establish
    # that a particular patient belongs to an unsupported context cell.
    localized = w1 | w2
    possible = np.asarray(lexical["query_ambiguous"], bool) | np.asarray(
        factors["query_ambiguous"], bool
    )
    return {
        "query_localized": localized.tolist(),
        "query_ambiguous": (possible & ~localized).tolist(),
        "active": bool(groups or latent),
        "hard": lexical["hard"] or factors["hard"],
        "lexical": lexical,
        "factors": factors,
    }, localized
