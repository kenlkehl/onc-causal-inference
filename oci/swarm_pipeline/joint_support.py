"""Context-only screens for limited support across measurement and text features.

A warning describes the observed data. No finite set of empty-cell tests
can distinguish a structural zero from arbitrarily small positive assignment.
"""

from __future__ import annotations

import hashlib
import math
import re

import numpy as np
from scipy.stats import hypergeom

_EXCLUDED_ENC_AXIS_RE = re.compile(
    r"(?:^|__|_)(?:w30|w90|w180|w365|order|after|overlap)(?:__|_|[0-9]|$)"
)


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
                groups[tag][2][:] |= groups[tag][1] != eg
                groups[tag][1][:] &= eg
            elif len(groups) < 256:
                groups[tag] = (cg, eg.copy(), ~observed)
    return list(groups.values())


def _axes(study, cache, *, encounter_support=None, encounter_support_names=None, drop_redundant_windows=False):
    """Pool available measurements including latest/median TS and encounter support axes."""
    if study.X_manual_ctx is not None:
        for i in range(study.d_manual):
            yield "manual", study.X_manual_ctx[:, i], study.X_manual_q[:, i]
    if encounter_support is not None:
        enc_ctx, enc_q = encounter_support
        if enc_ctx is not None and enc_q is not None and enc_ctx.ndim == 2 and enc_ctx.shape[1] > 0:
            for j in range(enc_ctx.shape[1]):
                if (
                    drop_redundant_windows
                    and encounter_support_names is not None
                    and j < len(encounter_support_names)
                    and _EXCLUDED_ENC_AXIS_RE.search(str(encounter_support_names[j])) is not None
                ):
                    continue
                yield "encounter", enc_ctx[:, j], enc_q[:, j]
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
    """Canonical missing-safe sign-invariant rank key (M1c P0-R05: NaN -> -1 fixed in both dirs)."""
    keep = np.isfinite(x)
    if not np.any(keep):
        return 0, hashlib.sha256(b"").digest()
    _, inverse = np.unique(x[keep], return_inverse=True)
    rank = np.full(len(x), -1, dtype=np.int64)
    rank[keep] = inverse
    reverse = np.full(len(x), -1, dtype=np.int64)
    reverse[keep] = inverse.max() - inverse
    key = min(rank.tobytes(), reverse.tobytes())
    return -int(keep.sum()), hashlib.sha256(key).digest()


def _measurements(study, cache, *, encounter_support=None):
    measurements = []
    for source, x, xq in _axes(study, cache, encounter_support=encounter_support):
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


def _build_dedup_univariate_axes(axes_iter, n, *, base_min_run):
    """Non-circular, deduplicated univariate axis pool with explicit finite-presence indicators (P0-10).

    Constructed strictly from context covariates BEFORE computing k_min. Includes explicit
    binary finite-presence indicators for every partially-missing axis (catching walls
    expressed by presence of a constant measurement!) and deduplicates identical context
    rank signatures (saving redundant Bonferroni multiplicity without dropping unique axes).
    """
    seen_sigs = set()
    pool = []
    for source, x_raw, xq_raw in axes_iter:
        x = np.asarray(x_raw, dtype=float)
        xq = np.asarray(xq_raw, dtype=float)
        fin = np.isfinite(x)
        n_fin = int(fin.sum())
        if n_fin < base_min_run:
            continue
        # 1. Explicit binary finite-presence indicator whenever partially missing (P0-10)
        if base_min_run <= n_fin <= n - base_min_run:
            pres_x = fin.astype(float)
            pres_q = np.isfinite(xq).astype(float)
            sig_p = _rank_key(pres_x)
            if sig_p not in seen_sigs:
                seen_sigs.add(sig_p)
                pool.append((f"{source}:finite_present", pres_x, pres_q, np.ones(n, dtype=bool), sig_p[1]))
        # 2. Continuous / ordinal axis when genuinely varying among finite rows
        xf = x[fin]
        if float(np.min(xf)) < float(np.max(xf)):
            sig_v = _rank_key(x)
            if sig_v not in seen_sigs:
                seen_sigs.add(sig_v)
                pool.append((str(source), x, xq, fin, sig_v[1]))
    return pool


def _scan_monotone_axis_pool(
    pool,
    assignment,
    n_query,
    *,
    e_oof=None,
    floor=0.08,
    level=0.025,
):
    """Exact order-statistic FWER scan with pinned corroboration & incremental disjoint selection (M1c P0-R05)."""
    n = len(assignment)
    warn = np.zeros(n_query, dtype=bool)
    ambig = np.zeros(n_query, dtype=bool)
    ctx_arm0 = np.zeros(n, dtype=bool)
    ctx_arm1 = np.zeros(n, dtype=bool)
    base_min_run = max(24, math.ceil(0.04 * n))

    d_var = len(pool)
    if d_var == 0:
        return (
            {
                "active": False,
                "tests": 0,
                "n_axes": 0,
                "hits": 0,
                "min_run": base_min_run,
                "strongest": None,
                "rules": [],
            },
            warn,
            ambig,
            ctx_arm0,
            ctx_arm1,
        )

    family = 4 * d_var
    min_run = max(
        base_min_run,
        math.ceil(math.log(float(level) / float(family)) / math.log1p(-float(floor))),
    )
    n1_tot = int(np.sum(assignment == 1))
    n0_tot = n - n1_tot
    p_bar0 = float(n0_tot) / float(max(n, 1))
    p_bar1 = float(n1_tot) / float(max(n, 1))
    candidates_by_arm = {0: [], 1: []}

    for src_lbl, x, xq, fin, axis_hash in pool:
        fin_idx = np.flatnonzero(fin)
        order = fin_idx[np.argsort(x[fin_idx], kind="stable")]
        ctx_has_nan = bool(not fin.all())
        for sign in (1, -1):
            ids = order if sign == 1 else order[::-1]
            sx = sign * x
            sx_ord = sx[ids]
            for missing_arm in (0, 1):
                opp = assignment[ids] == missing_arm
                all_fin_empty_arm = not bool(np.any(opp))
                if not all_fin_empty_arm:
                    first = int(np.argmax(opp))
                    if first < min_run:
                        continue
                    v_stop = float(sx_ord[first])
                    keep = fin & (sx < v_stop)
                else:
                    if int(fin.sum()) >= n:
                        continue
                    keep = fin.copy()
                size = int(keep.sum())
                if size < min_run or size >= n:
                    continue
                last_val = float(np.max(sx[keep]))
                rem_fin = fin & (~keep)
                if np.any(rem_fin) and float(np.min(sx[rem_fin])) <= last_val:
                    continue

                same_tot = n1_tot if missing_arm == 0 else n0_tot
                p_hyp = float(hypergeom.sf(size - 1, n, same_tot, size))
                p_hyp_bonf = float(family) * p_hyp
                fam_bound = float(family) * math.exp(size * math.log1p(-float(floor)))
                mean_e = None if e_oof is None else float(np.mean(e_oof[keep]))
                # Pinned M1c corroboration: F_uni * p_hyp < 1e-3 OR mean(e_a_oof) <= min(0.20, p_bar_a - 0.10)
                e_ok = False
                if mean_e is not None:
                    mean_e_arm = (1.0 - mean_e) if missing_arm == 0 else mean_e
                    p_bar_arm = p_bar0 if missing_arm == 0 else p_bar1
                    e_ok = bool(mean_e_arm <= min(0.20, p_bar_arm - 0.10))
                if not (e_ok or p_hyp_bonf < 1e-3):
                    continue

                q_fin = np.isfinite(xq)
                # Explicit handling of entirely-missing-arm finite support (M1d P0-C04):
                # when all finite context rows lack missing_arm, the predicate is finite presence.
                q_hit = q_fin.copy() if all_fin_empty_arm else (q_fin & ((sign * xq) <= last_val))
                q_amb = (~q_fin) if (not ctx_has_nan) else np.zeros(n_query, dtype=bool)
                candidates_by_arm[missing_arm].append(
                    (
                        p_hyp,
                        -size,
                        axis_hash,
                        src_lbl,
                        sign,
                        last_val,
                        keep,
                        q_hit,
                        q_amb,
                        mean_e,
                        fam_bound,
                        p_hyp_bonf,
                    )
                )

    # Incremental disjoint multi-prefix selection (M1c P0-R05: prevents correlated-axis bleed!)
    hits = 0
    best = None
    best_key = None
    rules = []
    for missing_arm in (0, 1):
        cands = candidates_by_arm[missing_arm]
        if not cands:
            continue
        cands.sort(key=lambda t: (t[0], t[1], t[2]))
        u_arm = ctx_arm0 if missing_arm == 0 else ctx_arm1
        for (
            p_hyp,
            neg_size,
            _ah,
            src_lbl,
            sign,
            last_val,
            keep,
            q_hit,
            q_amb,
            mean_e,
            fam_bound,
            p_hyp_bonf,
        ) in cands:
            size = -int(neg_size)
            if hits > 0 and np.any(u_arm):
                disjoint_inc = int(np.sum(keep & (~u_arm)))
                if disjoint_inc < min_run:
                    continue
            u_arm |= keep
            warn |= q_hit
            ambig |= q_amb
            hits += 1
            rules.append((missing_arm, sign, last_val, keep, q_hit))
            ck = (p_hyp, -size, _ah)
            if best_key is None or ck < best_key:
                best_key = ck
                best = {
                    "n_cell": int(size),
                    "missing_arm": int(missing_arm),
                    "measurement": f"univariate_monotone:{src_lbl}",
                    "mean_e_oof": mean_e,
                    "family_bound": float(fam_bound),
                    "p_hypergeom_bonf": float(p_hyp_bonf),
                }

    return (
        {
            "active": True,
            "tests": int(family),
            "n_axes": int(d_var),
            "hits": int(hits),
            "min_run": int(min_run),
            "strongest": best,
            "rules": rules,
        },
        warn,
        ambig,
        ctx_arm0,
        ctx_arm1,
    )


def _univariate_monotone_scan(
    study,
    cache,
    encounter_support,
    assignment,
    n_query,
    *,
    e_oof=None,
    floor=0.08,
    level=0.025,
    include_non_encounter=True,
    encounter_support_names=None,
):
    """Non-circular, deduplicated univariate monotone-prefix scan (P0-10).

    Splits encounter axes and manual/longitudinal axes cleanly inside ``level`` (alpha_uni = 0.025),
    omitting redundant fixed-window duplicates when encounter axis names are available, adding
    explicit binary finite-presence indicators for partial-missingness axes, and guaranteeing
    strict tie-boundary testing (x_(k) != x_(k+1), k < n).
    """
    n = len(assignment)
    warn = np.zeros(n_query, dtype=bool)
    ambig = np.zeros(n_query, dtype=bool)
    ctx_arm0 = np.zeros(n, dtype=bool)
    ctx_arm1 = np.zeros(n, dtype=bool)
    result = {
        "active": False,
        "tests": 0,
        "floor": float(floor),
        "level": float(level),
        "hard": False,
        "hits": 0,
        "n_axes": 0,
        "context_rows": 0,
        "localized_rows": 0,
        "ambiguous_rows": 0,
        "query_localized": warn.tolist(),
        "query_ambiguous": ambig.tolist(),
        "strongest": None,
    }
    if n < 24:
        return result, warn, ambig, ctx_arm0, ctx_arm1

    base_min_run = max(24, math.ceil(0.04 * n))
    enc_axes = []
    if encounter_support is not None:
        enc_ctx, enc_q = encounter_support
        if enc_ctx is not None and enc_q is not None and enc_ctx.ndim == 2 and enc_ctx.shape[1] > 0:
            for j in range(enc_ctx.shape[1]):
                if (
                    encounter_support_names is not None
                    and j < len(encounter_support_names)
                    and _EXCLUDED_ENC_AXIS_RE.search(str(encounter_support_names[j])) is not None
                ):
                    continue
                enc_axes.append(("encounter", enc_ctx[:, j], enc_q[:, j]))

    other_axes = []
    if include_non_encounter:
        other_axes = [
            (src, x, xq)
            for src, x, xq in _axes(study, cache, encounter_support=None)
        ]

    enc_pool = _build_dedup_univariate_axes(enc_axes, n, base_min_run=base_min_run) if enc_axes else []
    oth_pool = _build_dedup_univariate_axes(other_axes, n, base_min_run=base_min_run) if other_axes else []
    active_pools = [p for p in (enc_pool, oth_pool) if p]
    if not active_pools:
        return result, warn, ambig, ctx_arm0, ctx_arm1
    sub_level = float(level) / float(len(active_pools))

    best = None
    best_key = None
    total_tests = 0
    total_axes = 0
    total_hits = 0

    for pool in active_pools:
        g_res, g_w, g_amb, g_c0, g_c1 = _scan_monotone_axis_pool(
            pool, assignment, n_query, e_oof=e_oof, floor=floor, level=sub_level
        )
        total_tests += int(g_res["tests"])
        total_axes += int(g_res["n_axes"])
        total_hits += int(g_res["hits"])
        warn |= g_w
        ambig |= g_amb
        ctx_arm0 |= g_c0
        ctx_arm1 |= g_c1
        gh = g_res["strongest"]
        if gh is not None:
            ck = (int(gh["n_cell"]), -round(float(gh["family_bound"]), 12))
            if best_key is None or ck > best_key:
                best_key = ck
                best = gh

    ctx_any = ctx_arm0 | ctx_arm1
    n_hits = int(ctx_any.sum())
    ambig &= ~warn
    result.update(
        active=True,
        tests=total_tests,
        n_axes=total_axes,
        hits=total_hits,
        context_rows=n_hits,
        hard=bool(n_hits >= base_min_run),
        strongest=best,
        localized_rows=int(warn.sum()),
        ambiguous_rows=int(ambig.sum()),
        query_localized=warn.tolist(),
        query_ambiguous=ambig.tolist(),
    )
    return result, warn, ambig, ctx_arm0, ctx_arm1


def _groups_from_csr(ctx_mat, eval_mat, *, min_group):
    """Build repeated token presence/absence groups strictly from ctx_mat (zero eval DF leak)."""
    if ctx_mat is None:
        return []
    n = int(ctx_mat.shape[0])
    nq = int(eval_mat.shape[0]) if eval_mat is not None else 0
    ctx = ctx_mat.tocsc()
    q = eval_mat.tocsc() if eval_mat is not None else None
    observed = (
        np.diff(q.tocsr().indptr) > 0 if q is not None else np.zeros(nq, dtype=bool)
    )
    counts = np.diff(ctx.indptr)
    use = np.flatnonzero((counts >= min_group) & (n - counts >= min_group))
    groups = {}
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
                groups[tag][2][:] |= groups[tag][1] != eg
                groups[tag][1][:] &= eg
            elif len(groups) < 256:
                groups[tag] = (cg, eg.copy(), ~observed)
    return list(groups.values())


def fit_fold_local_positivity_partition(
    study,
    cache,
    folds,
    *,
    e_oof=None,
    encounter_support=None,
    encounter_support_names=None,
    floor=0.08,
    level=0.025,
    joint_level=0.025,
    include_joint=True,
):
    """Fit ONE fold-local positivity partition U_a^{(k)} strictly on D_{-k} (M1d P0-C04).

    For each outer fold k, learns BOTH univariate monotone-prefix/finite-presence rules
    (budget ``level = 0.025``) AND optional joint lexical/factor rules (total budget
    ``joint_level = 0.025``, split across active joint families) strictly on
    tr_k = (folds != k) — ZERO contact with va_k = (folds == k) labels or DF — and fuses
    them deterministically per missing arm onto both tr_k and va_k.
    """
    from .phrase_factors import fit_sentence_factors, sentence_set

    n = study.n_ctx
    a_all = np.asarray(study.A_ctx, dtype=np.int64)
    fp0 = {}
    fp1 = {}

    # Assemble raw context axis columns once (pure covariates, zero treatment contact)
    raw_enc = []
    if encounter_support is not None:
        enc_ctx = encounter_support[0]
        if enc_ctx is not None and enc_ctx.ndim == 2 and enc_ctx.shape[1] > 0:
            for j in range(enc_ctx.shape[1]):
                if (
                    encounter_support_names is not None
                    and j < len(encounter_support_names)
                    and _EXCLUDED_ENC_AXIS_RE.search(str(encounter_support_names[j])) is not None
                ):
                    continue
                raw_enc.append(("encounter", np.asarray(enc_ctx[:, j], dtype=float)))

    raw_other = []
    if study.X_manual_ctx is not None:
        for j in range(study.d_manual):
            raw_other.append(("manual", np.asarray(study.X_manual_ctx[:, j], dtype=float)))
    if cache is not None and cache.ctx_parsed is not None:
        from collections import Counter

        for attr, idx in (("ts_val_stats", (0, 16)), ("text_num_val_stats", (0, 12))):
            ctx_p = [getattr(p, attr) for p in cache.ctx_parsed]
            cnt = Counter(k for row in ctx_p for k in row)
            for name in sorted(cnt):
                if cnt[name] < max(16, 0.05 * len(ctx_p)):
                    continue
                for j in idx:
                    raw_other.append(
                        (attr, np.array([row[name][j] if name in row else np.nan for row in ctx_p], dtype=float))
                    )

    csr_all = cache.ctx_csr.all_log_tf.tocsr() if (include_joint and cache is not None and cache.ctx_csr is not None) else None
    hist_sets = (
        list(map(sentence_set, study.histories_ctx))
        if (include_joint and study.histories_ctx is not None)
        else None
    )

    for k in np.unique(folds):
        ki = int(k)
        tr_idx = np.flatnonzero(folds != k)
        va_idx = np.flatnonzero(folds == k)
        n_tr = tr_idx.size
        n_va = va_idx.size
        u0_tr = np.zeros(n_tr, dtype=bool)
        u0_va = np.zeros(n_va, dtype=bool)
        u1_tr = np.zeros(n_tr, dtype=bool)
        u1_va = np.zeros(n_va, dtype=bool)
        if n_tr < 24:
            fp0[ki] = (u0_tr, u0_va)
            fp1[ki] = (u1_tr, u1_va)
            continue

        base_mr = max(24, math.ceil(0.04 * n_tr))
        e_tr = None if e_oof is None else np.asarray(e_oof[tr_idx], dtype=float)
        a_tr = a_all[tr_idx]

        # 1. Fold-local univariate monotone-prefix + finite-presence screen (alpha_uni = level)
        enc_pair = [(s, col[tr_idx], col[va_idx]) for s, col in raw_enc]
        oth_pair = [(s, col[tr_idx], col[va_idx]) for s, col in raw_other]
        p_enc = _build_dedup_univariate_axes(enc_pair, n_tr, base_min_run=base_mr) if enc_pair else []
        p_oth = _build_dedup_univariate_axes(oth_pair, n_tr, base_min_run=base_mr) if oth_pair else []
        pools = [p for p in (p_enc, p_oth) if p]
        if pools:
            sub_lvl = float(level) / float(len(pools))
            for pool in pools:
                g_res, _, _, _, _ = _scan_monotone_axis_pool(
                    pool, a_tr, n_va, e_oof=e_tr, floor=floor, level=sub_lvl
                )
                for miss_a, _, _, tr_hit, va_hit in g_res["rules"]:
                    if miss_a == 0:
                        u0_tr |= tr_hit
                        u0_va |= va_hit
                    else:
                        u1_tr |= tr_hit
                        u1_va |= va_hit

        # 2. Fold-local deterministic joint lexical + factor fusion (total budget = joint_level)
        if include_joint and (csr_all is not None or hist_sets is not None):
            m_g = max(12, math.ceil(0.025 * n_tr))
            g_lex = (
                _groups_from_csr(csr_all[tr_idx], csr_all[va_idx], min_group=m_g)
                if csr_all is not None
                else []
            )
            g_lat = []
            if hist_sets is not None:
                tr_h = [hist_sets[int(i)] for i in tr_idx]
                va_h = [hist_sets[int(i)] for i in va_idx]
                z_tr, z_va, p_tr, k_va = fit_sentence_factors(
                    tr_h, va_h, return_known=True, axis_known=True
                )
                g_lat = _factor_groups(z_tr, z_va, p_tr, k_va, min_group=m_g)
            if g_lex or g_lat:
                meas_tr = []
                for src, xt, xv in enc_pair + oth_pair:
                    fin = xt[np.isfinite(xt)]
                    if len(fin) > 1 and float(np.min(fin)) < float(np.max(fin)):
                        meas_tr.append((_rank_key(xt), src, xt, xv))
                meas_tr.sort(key=lambda r: r[0])
                end = min(64, len(meas_tr))
                while 0 < end < len(meas_tr) and meas_tr[end - 1][0] == meas_tr[end][0]:
                    end -= 1
                meas_tr = meas_tr[:end]
                j_lvl = (0.5 * float(joint_level)) if (g_lex and g_lat) else float(joint_level)
                for g_fam in (g_lex, g_lat):
                    if not g_fam:
                        continue
                    j_res, _ = _scan(
                        g_fam, meas_tr, a_tr, n_va, floor=floor, level=j_lvl, e_oof=e_tr
                    )
                    if j_res["hits"] > 0:
                        u0_tr |= np.asarray(j_res["context_hit_arm0"], dtype=bool)
                        u1_tr |= np.asarray(j_res["context_hit_arm1"], dtype=bool)
                        u0_va |= np.asarray(j_res["query_hit_arm0"], dtype=bool)
                        u1_va |= np.asarray(j_res["query_hit_arm1"], dtype=bool)

        fp0[ki] = (u0_tr, u0_va)
        fp1[ki] = (u1_tr, u1_va)
    return fp0, fp1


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
    """Familywise bound for empty prefixes under independent assignments."""
    n = len(assignment)
    warn = np.zeros(n_query, dtype=bool)
    if unknown is None:
        unknown = np.zeros(n_query, dtype=bool)
    possible = np.zeros(n_query, dtype=bool)
    hit_rows = np.zeros(n, dtype=bool)
    hit_arm0 = np.zeros(n, dtype=bool)
    hit_arm1 = np.zeros(n, dtype=bool)
    q_hit_arm0 = np.zeros(n_query, dtype=bool)
    q_hit_arm1 = np.zeros(n_query, dtype=bool)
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
        "context_hit_arm0": hit_arm0.tolist(),
        "context_hit_arm1": hit_arm1.tolist(),
        "query_hit_arm0": q_hit_arm0.tolist(),
        "query_hit_arm1": q_hit_arm1.tolist(),
    }
    if not family:
        return result, warn
    min_run = math.ceil(math.log(level / family) / math.log1p(-floor))
    result.update(min_run=min_run, n_groups=len(groups), n_measurements=len(axes))
    if min_run > max(np.count_nonzero(g[0]) for g in groups):
        return result, warn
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
        q_matched = g[1] & query & ~uncertain
        if int(missing) == 0:
            hit_arm0[rows] = True
            q_hit_arm0[:] |= q_matched
        else:
            hit_arm1[rows] = True
            q_hit_arm1[:] |= q_matched
        warn[:] |= q_matched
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
    result["context_hit_arm0"] = hit_arm0.tolist()
    result["context_hit_arm1"] = hit_arm1.tolist()
    result["query_hit_arm0"] = q_hit_arm0.tolist()
    result["query_hit_arm1"] = q_hit_arm1.tolist()
    return result, warn


def _factor_groups(z, zq, ctx_present, q_present, *, min_group):
    """Split each observed factor at its maximum between-group variance."""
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


def joint_assignment_screen(
    study,
    cache,
    *,
    e_oof=None,
    encounter_support=None,
    encounter_support_names=None,
    include_univariate_monotone=False,
    level=None,
):
    """Screen raw terms, recurrent-phrase axes, and untruncated monotone prefixes.

    Allocates explicit global multiplicity budget <= 0.05 across active families (M1c P0-R05):
    alpha_uni = 0.025 + alpha_joint = 0.025 when univariate monotone scan is enabled
    (or honors explicit ``level`` for the joint family).
    """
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
    axes = (
        _measurements(study, cache, encounter_support=encounter_support)
        if groups or latent
        else []
    )
    run_uni = bool(include_univariate_monotone or encounter_support is not None)
    joint_budget = float(level) if level is not None else (0.025 if run_uni else 0.05)
    level_joint = (0.5 * joint_budget) if (groups and latent) else joint_budget
    lexical, w1 = _scan(groups, axes, study.A_ctx, study.n_q, level=level_joint, e_oof=e_oof)
    factors, w2 = _scan(latent, axes, study.A_ctx, study.n_q, level=level_joint, e_oof=e_oof)
    if run_uni:
        uni_diag, w_uni, amb_uni, uni_c0, uni_c1 = _univariate_monotone_scan(
            study,
            cache,
            encounter_support,
            study.A_ctx,
            study.n_q,
            e_oof=e_oof,
            floor=0.08,
            level=0.025,
            include_non_encounter=bool(include_univariate_monotone),
            encounter_support_names=encounter_support_names,
        )
    else:
        w_uni = np.zeros(study.n_q, dtype=bool)
        amb_uni = np.zeros(study.n_q, dtype=bool)
        uni_c0 = np.zeros(n, dtype=bool)
        uni_c1 = np.zeros(n, dtype=bool)
        uni_diag = {
            "active": False,
            "tests": 0,
            "floor": 0.08,
            "level": 0.025,
            "hard": False,
            "hits": 0,
            "n_axes": 0,
            "context_rows": 0,
            "localized_rows": 0,
            "ambiguous_rows": 0,
            "query_localized": w_uni.tolist(),
            "query_ambiguous": amb_uni.tolist(),
            "strongest": None,
        }
    localized = w1 | w2 | w_uni
    possible = (
        np.asarray(lexical["query_ambiguous"], bool)
        | np.asarray(factors["query_ambiguous"], bool)
        | amb_uni
    )
    ctx_arm0 = (
        np.asarray(lexical["context_hit_arm0"], bool)
        | np.asarray(factors["context_hit_arm0"], bool)
        | uni_c0
    )
    ctx_arm1 = (
        np.asarray(lexical["context_hit_arm1"], bool)
        | np.asarray(factors["context_hit_arm1"], bool)
        | uni_c1
    )
    out = {
        "query_localized": localized.tolist(),
        "query_ambiguous": (possible & ~localized).tolist(),
        "active": bool(groups or latent or uni_diag["active"]),
        "hard": bool(lexical["hard"] or factors["hard"] or uni_diag["hard"]),
        "lexical": lexical,
        "factors": factors,
        "context_hit_arm0": ctx_arm0.tolist(),
        "context_hit_arm1": ctx_arm1.tolist(),
    }
    if run_uni:
        out["univariate_monotone"] = uni_diag
    return out, localized
