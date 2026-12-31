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


def _rank_key_with_orientation(x):
    """Canonical missing-safe sign-invariant rank key + orientation (M1f P1-D03).

    Maps finite values to dense ranks 0..m-1 and NaN/nonfinite to -1 in both directions.
    Returns ``((neg_n_fin, sha256_digest), ori)`` where ``ori in (+1, -1)`` aligns ``x``
    to the canonical orientation so sign-reversed rank ties (e.g. x_2 = -x_1) share the
    exact same key and opposite canonical orientation.
    """
    keep = np.isfinite(x)
    if not np.any(keep):
        return (0, hashlib.sha256(b"").digest()), 1
    _, inverse = np.unique(x[keep], return_inverse=True)
    rank = np.full(len(x), -1, dtype=np.int64)
    rank[keep] = inverse
    reverse = np.full(len(x), -1, dtype=np.int64)
    reverse[keep] = inverse.max() - inverse
    r_b = rank.tobytes()
    rev_b = reverse.tobytes()
    if r_b <= rev_b:
        return (-int(keep.sum()), hashlib.sha256(r_b).digest()), 1
    return (-int(keep.sum()), hashlib.sha256(rev_b).digest()), -1


def _rank_key(x):
    """Canonical missing-safe sign-invariant rank key (M1c P0-R05: NaN -> -1 fixed in both dirs)."""
    return _rank_key_with_orientation(x)[0]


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


def _axis_source_priority(source: str) -> int:
    """Deterministic source priority for rank-identical axis dedup (M1e P1-D03)."""
    s = str(source)
    if s.endswith(":finite_present"):
        return 3
    if s == "manual":
        return 0
    if s in ("ts_val_stats", "text_num_val_stats"):
        return 1
    return 2


def _sorted_finite_sha256(x: np.ndarray, fin: np.ndarray) -> bytes:
    """Canonical SHA-256 of sorted finite training values for deterministic tie-breaks."""
    xf = np.sort(np.asarray(x[fin], dtype=np.float64))
    return hashlib.sha256(xf.tobytes()).digest()


def _position_preserving_mask_hash(mask_tr: np.ndarray, rule_sig: str = "") -> str:
    """Index-ordered position-preserving training mask SHA-256 (M1f P1-D03).

    Hashes ONLY ``mask_tr.astype(np.uint8).tobytes()`` so complete ordering ties with
    identical ``(hypergeom_p, -k_count, mask_tr)`` across families or axes collapse cleanly
    into one equivalence class for conservative query intersection.
    """
    _ = rule_sig
    return hashlib.sha256(np.asarray(mask_tr, dtype=np.uint8).tobytes()).hexdigest()


def _fuse_arm_predicates(
    predicates: list[dict],
    n: int,
    n_query: int,
    *,
    k_inc: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    """Frozen deterministic arm localization & complete-tie equivalence-class fusion (M1f P1-D03).

    - Empty per-arm candidate list -> empty unsupported region (all False).
    - Groups candidates sharing identical ``(exact_hypergeom_p, -k_count, mask_tr_sha256)``
      into one equivalence class whose query mask is the conservative intersection across
      all tied members (invariant to column order, axis sign flips, and family order!).
    - Processes equivalence classes in strictly ascending lexicographic order of that key:
      sets U_a <- E_1, and absorbs E_m (m >= 2) iff |M_tr^(m) \\ U_a| >= k_inc.
    """
    ctx_arm0 = np.zeros(n, dtype=bool)
    ctx_arm1 = np.zeros(n, dtype=bool)
    q_arm0 = np.zeros(n_query, dtype=bool)
    q_arm1 = np.zeros(n_query, dtype=bool)
    accepted: list[dict] = []

    for arm in (0, 1):
        cands = [p for p in predicates if int(p["arm_missing"]) == arm]
        if not cands:
            continue
        equiv: dict[tuple[float, int, str], list[dict]] = {}
        for p in cands:
            m_hash = str(
                p.get("mask_hash")
                or _position_preserving_mask_hash(np.asarray(p["mask_ctx"], dtype=bool))
            )
            key = (float(p["hypergeom_p"]), -int(p["k_count"]), m_hash)
            equiv.setdefault(key, []).append(p)
        u_arm = ctx_arm0 if arm == 0 else ctx_arm1
        q_arm = q_arm0 if arm == 0 else q_arm1
        first_taken = False
        for key in sorted(equiv.keys()):
            grp = equiv[key]
            m_ctx = np.asarray(grp[0]["mask_ctx"], dtype=bool)
            q_masks = [np.asarray(p["mask_q"], dtype=bool) for p in grp]
            m_q_inter = q_masks[0].copy()
            for qm in q_masks[1:]:
                m_q_inter &= qm
            if first_taken and np.any(u_arm):
                if int(np.sum(m_ctx & (~u_arm))) < int(k_inc):
                    continue
            u_arm |= m_ctx
            q_arm |= m_q_inter
            first_taken = True
            rule_ids = sorted({str(p.get("rule_id", "")) for p in grp})
            accepted.append(
                {
                    "arm_missing": int(arm),
                    "mask_ctx": m_ctx.tolist(),
                    "mask_q": m_q_inter.tolist(),
                    "k_count": int(-key[1]),
                    "hypergeom_p": float(key[0]),
                    "rule_id": "|".join(rule_ids),
                    "mask_hash": key[2],
                }
            )
    return ctx_arm0, ctx_arm1, q_arm0, q_arm1, accepted


def _build_dedup_univariate_axes(axes_iter, n, *, base_min_run):
    """Non-circular, deduplicated univariate axis pool with sign-reversed rank-tie groups (M1f P1-D03).

    Constructed strictly from context covariates BEFORE computing k_min. Includes explicit
    binary finite-presence indicators for every partially-missing axis. Among columns sharing
    ``k_rank``, keeps ONLY the highest-priority source (0: manual < 1: longitudinal_ts <
    2: encounter < 3: finite_present) and retains ALL columns within that winning source
    (including sign-reversed rank ties x_2 = -x_1!) as ONE indivisible rank-tied axis group
    whose query predicate is their conservative aligned intersection.
    """
    by_sig: dict[tuple, list[tuple[int, bytes, int, str, np.ndarray, np.ndarray, np.ndarray, int | None]]] = {}
    for item_ax in axes_iter:
        if len(item_ax) == 4:
            source, x_raw, xq_raw, col_idx_raw = item_ax
        else:
            source, x_raw, xq_raw = item_ax
            col_idx_raw = None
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
            sig_p, ori_p = _rank_key_with_orientation(pres_x)
            lbl_p = f"{source}:finite_present"
            fin_p = np.ones(n, dtype=bool)
            by_sig.setdefault(sig_p, []).append(
                (
                    _axis_source_priority(lbl_p),
                    _sorted_finite_sha256(pres_x, fin_p),
                    int(ori_p),
                    lbl_p,
                    pres_x,
                    pres_q,
                    fin_p,
                    col_idx_raw,
                )
            )
        # 2. Continuous / ordinal axis when genuinely varying among finite rows
        xf = x[fin]
        if float(np.min(xf)) < float(np.max(xf)):
            sig_v, ori_v = _rank_key_with_orientation(x)
            lbl_v = str(source)
            by_sig.setdefault(sig_v, []).append(
                (
                    _axis_source_priority(lbl_v),
                    _sorted_finite_sha256(x, fin),
                    int(ori_v),
                    lbl_v,
                    x,
                    xq,
                    fin,
                    col_idx_raw,
                )
            )

    pool = []
    for sig_key in sorted(by_sig.keys()):
        group = by_sig[sig_key]
        min_prio = min(t[0] for t in group)
        winners = [t for t in group if t[0] == min_prio]
        winners.sort(key=lambda t: (t[1], t[2], t[3]))
        best_lbl = winners[0][3]
        # Retain ALL winning-source columns sharing k_rank (incl. sign-reversed rank ties!)
        members = [(t[4], t[5], t[6], int(t[2]), t[7]) for t in winners]
        pool.append((best_lbl, members, sig_key[1]))
    return pool


def _scan_monotone_axis_pool(
    pool,
    assignment,
    n_query,
    *,
    e_oof=None,
    floor=0.08,
    level=0.025,
    rules_spec_out=None,
):
    """Exact order-statistic FWER scan with closed-interval query rules & complete-tie fusion (M1f P1-D03)."""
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
                "predicates": [],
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
    raw_preds: list[dict] = []
    meta_by_key: dict[tuple[int, float, int, str], dict] = {}
    amb_by_key: dict[tuple[int, float, int, str], np.ndarray] = {}
    spec_by_key: dict[tuple[int, float, int, str], list[dict]] = {}

    for src_lbl, members, axis_hash in pool:
        x_rep, _, fin_rep, ori_rep, _ = members[0]
        fin_idx = np.flatnonzero(fin_rep)
        order_rep = fin_idx[np.argsort(ori_rep * x_rep[fin_idx], kind="stable")]
        ctx_has_nan = bool(not fin_rep.all())
        for scan_dir in (1, -1):
            ids = order_rep if scan_dir == 1 else order_rep[::-1]
            s_rep = scan_dir * ori_rep
            sx_rep = s_rep * x_rep
            sx_ord = sx_rep[ids]
            for missing_arm in (0, 1):
                opp = assignment[ids] == missing_arm
                all_fin_empty_arm = not bool(np.any(opp))
                if not all_fin_empty_arm:
                    first = int(np.argmax(opp))
                    if first < min_run:
                        continue
                    v_stop = float(sx_ord[first])
                    keep = fin_rep & (sx_rep < v_stop)
                else:
                    if int(fin_rep.sum()) >= n:
                        continue
                    keep = fin_rep.copy()
                size = int(keep.sum())
                if size < min_run or size >= n:
                    continue
                last_val_rep = float(np.max(sx_rep[keep]))
                rem_fin = fin_rep & (~keep)
                if np.any(rem_fin) and float(np.min(sx_rep[rem_fin])) <= last_val_rep:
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

                # Closed training-support query predicate intersected across ALL aligned tied members:
                #   s_g = +1 -> isfinite(xq) & (xq <= x_(k))
                #   s_g = -1 -> isfinite(xq) & (xq >= x_(n_fin-k+1))   [exact sign-flip mirror!]
                #   finite exhaustion -> isfinite(xq)
                #   NaN query -> False (except finite-presence P_miss where pres_q=0.0 <= 0.0 -> True!)
                q_hit = np.ones(n_query, dtype=bool)
                q_amb = np.zeros(n_query, dtype=bool)
                member_specs: list[dict] = []
                all_members_exportable = rules_spec_out is not None
                for x_g, xq_g, fin_g, ori_g, col_idx_g in members:
                    q_fin = np.isfinite(xq_g)
                    if all_fin_empty_arm:
                        hit_j = q_fin.copy()
                        s_g = 1
                        last_val_g = 0.0
                    else:
                        s_g = scan_dir * ori_g
                        last_val_g = float(np.max((s_g * x_g)[keep]))
                        hit_j = q_fin & ((s_g * xq_g) <= last_val_g)
                    q_hit &= hit_j
                    if not ctx_has_nan:
                        q_amb |= ~q_fin
                    if all_members_exportable:
                        base_src = src_lbl.split(":")[0]
                        is_fin_pres = src_lbl.endswith(":finite_present")
                        if col_idx_g is not None and base_src in ("manual", "encounter"):
                            member_specs.append(
                                {
                                    "source": base_src,
                                    "col_idx": int(col_idx_g),
                                    "finite_present": bool(is_fin_pres),
                                    "sign": float(s_g),
                                    "thr": float(last_val_g),
                                    "all_fin": bool(all_fin_empty_arm),
                                }
                            )
                        else:
                            all_members_exportable = False

                rule_id = f"uni:{src_lbl}:arm{missing_arm}:{'fin' if all_fin_empty_arm else f'd{scan_dir}'}"
                m_hash = _position_preserving_mask_hash(keep)
                raw_preds.append(
                    {
                        "arm_missing": int(missing_arm),
                        "mask_ctx": keep.tolist(),
                        "mask_q": q_hit.tolist(),
                        "k_count": int(size),
                        "hypergeom_p": float(p_hyp),
                        "rule_id": rule_id,
                        "mask_hash": m_hash,
                    }
                )
                ck = (int(missing_arm), float(p_hyp), -int(size), m_hash)
                if all_members_exportable and member_specs:
                    spec_by_key.setdefault(ck, []).extend(member_specs)
                if ck not in meta_by_key:
                    meta_by_key[ck] = {
                        "n_cell": int(size),
                        "missing_arm": int(missing_arm),
                        "measurement": f"univariate_monotone:{src_lbl}",
                        "mean_e_oof": mean_e,
                        "family_bound": float(fam_bound),
                        "p_hypergeom_bonf": float(p_hyp_bonf),
                    }
                    amb_by_key[ck] = q_amb.copy()
                else:
                    amb_by_key[ck] |= q_amb

    # Complete-tie equivalence-class incremental disjoint fusion (M1f P1-D03)
    ctx_arm0, ctx_arm1, fused_q0, fused_q1, predicates = _fuse_arm_predicates(
        raw_preds, n, n_query, k_inc=min_run
    )
    warn |= fused_q0 | fused_q1
    best = None
    best_key = None
    rules = []
    for p in predicates:
        ck = (int(p["arm_missing"]), float(p["hypergeom_p"]), -int(p["k_count"]), str(p["mask_hash"]))
        if ck in amb_by_key:
            ambig |= amb_by_key[ck]
        if rules_spec_out is not None and ck in spec_by_key:
            rules_spec_out.append({"members": list(spec_by_key[ck])})
        rules.append(
            (
                int(p["arm_missing"]),
                np.asarray(p["mask_ctx"], dtype=bool),
                np.asarray(p["mask_q"], dtype=bool),
            )
        )
        ord_k = (float(p["hypergeom_p"]), -int(p["k_count"]), str(p["mask_hash"]))
        if best_key is None or ord_k < best_key:
            best_key = ord_k
            best = meta_by_key.get(ck)

    return (
        {
            "active": True,
            "tests": int(family),
            "n_axes": int(d_var),
            "hits": int(len(predicates)),
            "min_run": int(min_run),
            "strongest": best,
            "rules": rules,
            "predicates": predicates,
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
    rules_spec_out=None,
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
                enc_axes.append(("encounter", enc_ctx[:, j], enc_q[:, j], int(j)))

    other_axes = []
    if include_non_encounter:
        m_idx_ctr = 0
        for src, x, xq in _axes(study, cache, encounter_support=None):
            if src == "manual":
                other_axes.append((src, x, xq, m_idx_ctr))
                m_idx_ctr += 1
            else:
                other_axes.append((src, x, xq, None))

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
    min_run_max = base_min_run
    uni_preds = []

    for pool in active_pools:
        g_res, g_w, g_amb, g_c0, g_c1 = _scan_monotone_axis_pool(
            pool, assignment, n_query, e_oof=e_oof, floor=floor, level=sub_level,
            rules_spec_out=rules_spec_out,
        )
        total_tests += int(g_res["tests"])
        total_axes += int(g_res["n_axes"])
        total_hits += int(g_res["hits"])
        min_run_max = max(min_run_max, int(g_res["min_run"]))
        uni_preds.extend(g_res.get("predicates", []))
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
        min_run=min_run_max,
        context_rows=n_hits,
        hard=bool(n_hits >= base_min_run),
        strongest=best,
        localized_rows=int(warn.sum()),
        ambiguous_rows=int(ambig.sum()),
        query_localized=warn.tolist(),
        query_ambiguous=ambig.tolist(),
        predicates=uni_preds,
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


def _build_xmodal_groups_from_axes(
    axes_pairs: list[tuple[str, np.ndarray, np.ndarray]],
    n_tr: int,
    n_va: int,
    *,
    min_group: int,
    max_groups: int = 96,
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], list[tuple[np.ndarray, np.ndarray, int] | None]]:
    """Build strictly D_{-k}-local deduplicated binary/quartile groups from an axis pool (R11 Track B).

    Returns ``(groups, sources)`` where each group is ``(cg_tr, cg_va, ambig_va)`` compatible with
    ``_scan(...)`` and ``sources[i]`` stores ``(xt, xv, sign)`` for continuous quantile groups so a
    hit can run 1 alternating exact empty-prefix boundary refinement along the group axis.
    100% swap-symmetric, col-permutation invariant, and strictly D_{-k}-only.
    """
    raw_cands: list[tuple[int, bytes, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, int] | None]] = []
    half = 0.5 * float(n_tr)
    for _, xt_raw, xv_raw in axes_pairs:
        xt = np.asarray(xt_raw, dtype=np.float64)
        xv = np.asarray(xv_raw, dtype=np.float64)
        fin_t = np.isfinite(xt)
        fin_v = np.isfinite(xv)
        n_fin = int(np.sum(fin_t))
        # 1. Explicit finite/missingness predicates (catches partial-observation walls!)
        if min_group <= n_fin <= n_tr - min_group:
            for cg, eg in ((fin_t, fin_v), (~fin_t, ~fin_v)):
                tag = np.packbits(cg).tobytes()
                raw_cands.append((abs(int(np.sum(cg)) - int(round(half))), tag, cg.copy(), eg.copy(), None))
        if n_fin < min_group:
            continue
        xf = xt[fin_t]
        xmin, xmax = float(np.min(xf)), float(np.max(xf))
        if xmax <= xmin:
            continue
        # 2. Exact zero / positive split if applicable
        if xmin <= 0.0 < xmax:
            pos_t = fin_t & (xt > 0.0)
            pos_v = fin_v & (xv > 0.0)
            n_pos = int(np.sum(pos_t))
            if min_group <= n_pos <= n_tr - min_group:
                for cg, eg, sgn in ((pos_t, pos_v, -1), (~pos_t & fin_t, ~pos_v & fin_v, 1)):
                    cnt = int(np.sum(cg))
                    if min_group <= cnt <= n_tr - min_group:
                        tag = np.packbits(cg).tobytes()
                        raw_cands.append((abs(cnt - int(round(half))), tag, cg.copy(), eg.copy(), (xt, xv, sgn)))
        # 3. Empirical quartiles {0.25, 0.50, 0.75} strictly on fin_t
        for qp in (0.25, 0.50, 0.75):
            qv = float(np.quantile(xf, qp))
            hi_t = fin_t & (xt >= qv)
            hi_v = fin_v & (xv >= qv)
            lo_t = fin_t & (xt <= qv)
            lo_v = fin_v & (xv <= qv)
            for cg, eg, sgn in ((hi_t, hi_v, -1), (lo_t, lo_v, 1)):
                cnt = int(np.sum(cg))
                if min_group <= cnt <= n_tr - min_group:
                    tag = np.packbits(cg).tobytes()
                    raw_cands.append((abs(cnt - int(round(half))), tag, cg.copy(), eg.copy(), (xt, xv, sgn)))

    # Canonical col-perm-invariant deduplication (sorted by balance distance, then exact bit-pattern!)
    raw_cands.sort(key=lambda r: (r[0], r[1]))
    seen: dict[bytes, int] = {}
    groups: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    sources: list[tuple[np.ndarray, np.ndarray, int] | None] = []
    z_amb = np.zeros(n_va, dtype=bool)
    for _, tag, cg, eg, src in raw_cands:
        if tag in seen:
            pos = seen[tag]
            groups[pos][2][:] |= groups[pos][1] != eg
            groups[pos][1][:] &= eg
        elif len(groups) < max_groups:
            seen[tag] = len(groups)
            groups.append((cg, eg.copy(), z_amb.copy()))
            sources.append(src)
    return groups, sources


def _otsu_threshold_1d_sym(col_v: np.ndarray) -> float:
    """Deterministic unsupervised 1D Otsu 2-means threshold strictly on training rows."""
    s_c = np.sort(col_v)
    n_s = int(s_c.size)
    if n_s < 4 or float(s_c[-1]) <= float(s_c[0]):
        return float(np.median(s_c)) if n_s > 0 else 0.0
    cs_c = np.cumsum(s_c, dtype=np.float64)
    tot_c = float(cs_c[-1])
    k_c = np.arange(1, n_s, dtype=np.float64)
    valid_c = s_c[:-1] < s_c[1:]
    if not np.any(valid_c):
        return float(np.median(s_c))
    m1_c = cs_c[:-1] / k_c
    m2_c = (tot_c - cs_c[:-1]) / (float(n_s) - k_c)
    vb_c = np.where(valid_c, k_c * (float(n_s) - k_c) * ((m1_c - m2_c) ** 2), -1.0)
    best_i = int(np.argmax(vb_c))
    return 0.5 * (float(s_c[best_i]) + float(s_c[best_i + 1]))


def _fit_exact_sym_gini_tree(
    X: np.ndarray,
    a: np.ndarray,
    *,
    max_depth: int,
    min_leaf: int,
    col_sigs: list[str],
) -> tuple[Any, ...]:
    """Exact treatment-swap (A <-> 1-A) & column-permutation invariant Gini CART tree.

    Gini impurity ``2 * p * (1 - p)`` is bit-identical under ``a <-> 1 - a``; ties are broken
    exclusively by canonical column sorted-value SHA-256 signature and threshold value (zero
    column-index or label-orientation dependence).
    """
    n_tot = int(X.shape[0])
    d_tot = int(X.shape[1])

    def _build(rows: np.ndarray, depth: int) -> tuple[Any, ...]:
        nr = int(rows.size)
        n1 = int(np.sum(a[rows] == 1))
        n0 = nr - n1
        # Pure leaf or depth/size limit
        if depth >= max_depth or nr < 2 * min_leaf or n0 == 0 or n1 == 0:
            miss = 0 if (n0 == 0 and nr >= min_leaf) else (1 if (n1 == 0 and nr >= min_leaf) else -1)
            return ("leaf", miss, nr)
        # Parent weighted Gini = nr * (2 * p * (1 - p)) = 2 * n0 * n1 / nr
        parent_imp = 2.0 * float(n0) * float(n1) / float(nr)
        best_gain = 1e-12
        best_key: tuple[float, str, float] | None = None
        best_split: tuple[int, float, np.ndarray, np.ndarray] | None = None
        a_r = a[rows]
        for j in range(d_tot):
            xj = X[rows, j]
            ord_j = np.argsort(xj, kind="mergesort")
            xs = xj[ord_j]
            if float(xs[-1]) <= float(xs[0]):
                continue
            ys = (a_r[ord_j] == 1).astype(np.int64)
            cs1 = np.cumsum(ys)[:-1]
            nl = np.arange(1, nr, dtype=np.int64)
            nr_r = nr - nl
            valid = (xs[:-1] < xs[1:]) & (nl >= min_leaf) & (nr_r >= min_leaf)
            if not np.any(valid):
                continue
            v_idx = np.flatnonzero(valid)
            n1_l = cs1[v_idx].astype(np.float64)
            nl_f = nl[v_idx].astype(np.float64)
            n0_l = nl_f - n1_l
            n1_r = float(n1) - n1_l
            nr_f = nr_r[v_idx].astype(np.float64)
            n0_r = nr_f - n1_r
            # Exact symmetric weighted child Gini: 2 * n0_l * n1_l / nl + 2 * n0_r * n1_r / nr_r
            child_imp = 2.0 * (n0_l * n1_l / nl_f + n0_r * n1_r / nr_f)
            gains = parent_imp - child_imp
            loc_b = int(np.argmax(np.round(gains, 12)))
            g_b = float(gains[loc_b])
            if g_b <= best_gain - 1e-12:
                continue
            pos_b = int(v_idx[loc_b])
            thr_b = 0.5 * (float(xs[pos_b]) + float(xs[pos_b + 1]))
            cand_key = (round(g_b, 12), col_sigs[j], -round(thr_b, 10))
            if best_key is None or cand_key > best_key:
                best_gain = g_b
                best_key = cand_key
                l_mask = xj <= thr_b
                best_split = (j, thr_b, rows[l_mask], rows[~l_mask])
        if best_split is None:
            return ("leaf", -1, nr)
        j_s, thr_s, l_rows, r_rows = best_split
        return ("node", j_s, thr_s, _build(l_rows, depth + 1), _build(r_rows, depth + 1))

    return _build(np.arange(n_tot, dtype=np.int64), 0)


def _predict_exact_sym_gini_tree_missing(tree: tuple[Any, ...], X: np.ndarray) -> np.ndarray:
    """Return per-row missing-arm code in {-1, 0, 1} from an exact symmetric CART tree."""
    out = np.full(X.shape[0], -1, dtype=np.int8)

    def _rec(node: tuple[Any, ...], rows: np.ndarray) -> None:
        if rows.size == 0:
            return
        if node[0] == "leaf":
            out[rows] = int(node[1])
            return
        _, j, thr, left, right = node
        lm = X[rows, j] <= float(thr)
        _rec(left, rows[lm])
        _rec(right, rows[~lm])

    _rec(tree, np.arange(X.shape[0], dtype=np.int64))
    return out


def _step6_fold_local_sym_pos_tree(
    X_tr_f: np.ndarray,
    X_va_f: np.ndarray,
    a_tr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly D_{-k}-local inner-5-fold corroborated exact symmetric positivity tree (R11 Track B).

    Mirrors ``unified_v3.py`` OOF positivity tree (depths {2,3,4} x {otsu, raw}) strictly inside
    ``tr_idx = (folds != k)`` with exact A <-> 1-A swap equivariance and col-perm invariance!
    """
    from scipy import stats as sp_stats
    from .stratified_bounds import _swap_symmetric_folds_local

    n_tr = int(X_tr_f.shape[0])
    n_va = int(X_va_f.shape[0])
    u0_tr = np.zeros(n_tr, dtype=bool)
    u0_va = np.zeros(n_va, dtype=bool)
    u1_tr = np.zeros(n_tr, dtype=bool)
    u1_va = np.zeros(n_va, dtype=bool)
    n1_u = int(np.sum(a_tr == 1))
    n0_u = n_tr - n1_u
    if n_tr < 48 or min(n0_u, n1_u) < 10 or X_tr_f.shape[1] == 0:
        return u0_tr, u0_va, u1_tr, u1_va

    Xt = np.where(np.isfinite(X_tr_f), np.asarray(X_tr_f, dtype=np.float64), 0.0)
    Xv = np.where(np.isfinite(X_va_f), np.asarray(X_va_f, dtype=np.float64), 0.0)
    keep = np.ptp(Xt, axis=0) > 0.0
    if not np.any(keep):
        return u0_tr, u0_va, u1_tr, u1_va
    Xt = Xt[:, keep]
    Xv = Xv[:, keep]
    d_all = int(Xt.shape[1])

    p1_cap = min(max(float(n1_u) / float(n_tr), 0.05), 0.90)
    p0_cap = min(max(float(n0_u) / float(n_tr), 0.05), 0.90)
    in_folds = _swap_symmetric_folds_local(a_tr, 5, seed=733)
    depths = (2, 3, 4)
    views = (("otsu", True), ("raw", False))
    n_tests = 2 * len(depths) * len(views)
    min_cell = max(16, math.ceil(0.035 * n_tr))

    # Precompute canonical col-value SHA-256 signatures on Xt for exact col-perm-invariant tie-breaking
    all_sigs = [_sorted_finite_sha256(Xt[:, j], np.ones(n_tr, dtype=bool)) for j in range(d_all)]

    for d_pos in depths:
        for _, use_otsu in views:
            in_z0 = np.zeros(n_tr, dtype=bool)
            in_z1 = np.zeros(n_tr, dtype=bool)
            va_v0 = np.zeros(n_va, dtype=np.int32)
            va_v1 = np.zeros(n_va, dtype=np.int32)
            tr_v0 = np.zeros(n_tr, dtype=np.int32)
            tr_v1 = np.zeros(n_tr, dtype=np.int32)
            n_fit = 0
            for kp in range(5):
                itr = np.flatnonzero(in_folds != kp)
                iva = np.flatnonzero(in_folds == kp)
                if itr.size < 24 or np.unique(a_tr[itr]).size < 2:
                    continue
                msl = max(10 if use_otsu else 14, int(round((0.03 if use_otsu else 0.04) * itr.size)))
                if 2 * msl > itr.size:
                    continue
                Xit = Xt[itr]
                Xiv = Xt[iva]
                Xva_k = Xv
                Xtr_k = Xt
                sigs_k = all_sigs
                if Xit.shape[1] > 24:
                    # Exact swap-symmetric & col-perm-invariant top-24 screening
                    af = (a_tr[itr] == 1).astype(np.float64)
                    xc = Xit - np.mean(Xit, axis=0, keepdims=True)
                    yc = af - float(np.mean(af))
                    dn = np.sqrt(np.sum(xc * xc, axis=0) * float(np.sum(yc * yc)))
                    sc = np.where(dn > 1e-12, np.abs(xc.T @ yc) / np.maximum(dn, 1e-12), 0.0)
                    sc_r = np.round(sc, 10)
                    ord_c = sorted(range(d_all), key=lambda jj: (-float(sc_r[jj]), all_sigs[jj]))[:24]
                    Xit = Xit[:, ord_c]
                    Xiv = Xiv[:, ord_c]
                    Xva_k = Xva_k[:, ord_c]
                    Xtr_k = Xtr_k[:, ord_c]
                    sigs_k = [all_sigs[jj] for jj in ord_c]
                if use_otsu:
                    thrs = np.array([_otsu_threshold_1d_sym(Xit[:, jj]) for jj in range(Xit.shape[1])], dtype=np.float64)
                    Xit = (Xit > thrs[None, :]).astype(np.float64)
                    Xiv = (Xiv > thrs[None, :]).astype(np.float64)
                    Xva_k = (Xva_k > thrs[None, :]).astype(np.float64)
                    Xtr_k = (Xtr_k > thrs[None, :]).astype(np.float64)
                tree = _fit_exact_sym_gini_tree(
                    Xit, a_tr[itr], max_depth=int(d_pos), min_leaf=msl, col_sigs=sigs_k
                )
                n_fit += 1
                p_iv = _predict_exact_sym_gini_tree_missing(tree, Xiv)
                p_va = _predict_exact_sym_gini_tree_missing(tree, Xva_k)
                p_tr = _predict_exact_sym_gini_tree_missing(tree, Xtr_k)
                in_z0[iva[p_iv == 0]] = True
                in_z1[iva[p_iv == 1]] = True
                va_v0 += (p_va == 0).astype(np.int32)
                va_v1 += (p_va == 1).astype(np.int32)
                tr_v0 += (p_tr == 0).astype(np.int32)
                tr_v1 += (p_tr == 1).astype(np.int32)
            req = n_fit // 2 + 1 if n_fit > 0 else 999
            for miss_arm, oof_m, tr_v, va_v in ((0, in_z0, tr_v0, va_v0), (1, in_z1, tr_v1, va_v1)):
                nm = int(np.sum(oof_m))
                if nm < min_cell or nm >= n_tr:
                    continue
                n0m = int(np.sum(a_tr[oof_m] == 0))
                n1m = nm - n0m
                if (miss_arm == 0 and n0m != 0) or (miss_arm == 1 and n1m != 0):
                    continue
                n1r = n1_u - n1m
                n0r = n0_u - n0m
                if miss_arm == 0:
                    pf = float(sp_stats.fisher_exact([[n1m, 0], [n1r, n0r]], alternative="greater").pvalue)
                    pc = float(n_tests) * (p1_cap ** nm)
                else:
                    pf = float(sp_stats.fisher_exact([[0, n0m], [n1r, n0r]], alternative="less").pvalue)
                    pc = float(n_tests) * (p0_cap ** nm)
                if float(n_tests) * pf < 1e-4 and pc < 1e-3:
                    if miss_arm == 0:
                        u0_tr |= (tr_v >= req) | oof_m
                        u0_va |= (va_v >= req)
                    else:
                        u1_tr |= (tr_v >= req) | oof_m
                        u1_va |= (va_v >= req)
    return u0_tr, u0_va, u1_tr, u1_va


def fit_fold_local_positivity_partition(
    study,
    cache,
    folds,
    *,
    e_oof=None,
    encounter_support=None,
    encounter_support_names=None,
    encounters=None,
    floor=0.08,
    level=0.025,
    joint_level=0.025,
    include_joint=True,
    use_r11_positivity_wall_sharp: bool = False,
):
    """Fit ONE fold-local positivity partition U_a^{(k)} strictly on D_{-k} (M1d P0-C04 / Audit #2a P0-02).

    For each outer fold k, performs ALL empirical min-frequency filtering, encounter
    vocabulary/scaling fitting, univariate monotone-prefix/finite-presence rules
    (budget ``level = 0.025``), AND optional joint lexical/factor rules (total budget
    ``joint_level = 0.025``) strictly inside tr_k = (folds != k) — ZERO contact with
    va_k = (folds == k) labels, outcomes, or covariate preprocessing!
    """
    from collections import Counter

    from .encounter_features import fit_encounter_features
    from .phrase_factors import fit_sentence_factors, sentence_set

    n = study.n_ctx
    a_all = np.asarray(study.A_ctx, dtype=np.int64)
    fp0 = {}
    fp1 = {}

    # Fixed study-level manual columns (no empirical min-frequency or vocabulary selection!)
    raw_manual = []
    if study.X_manual_ctx is not None:
        for j in range(study.d_manual):
            raw_manual.append(("manual", np.asarray(study.X_manual_ctx[:, j], dtype=float)))

    # Fallback static encounter columns ONLY if caller did not pass EncounterSplits
    raw_enc_fallback = []
    if encounters is None and encounter_support is not None:
        enc_ctx = encounter_support[0]
        if enc_ctx is not None and enc_ctx.ndim == 2 and enc_ctx.shape[1] > 0:
            for j in range(enc_ctx.shape[1]):
                if (
                    encounter_support_names is not None
                    and j < len(encounter_support_names)
                    and _EXCLUDED_ENC_AXIS_RE.search(str(encounter_support_names[j])) is not None
                ):
                    continue
                raw_enc_fallback.append(("encounter", np.asarray(enc_ctx[:, j], dtype=float)))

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

        # Strictly D_{-k}-only encounter vocabulary & support_values fitting (P0-02)
        enc_pair = []
        if encounters is not None and getattr(encounters, "available", False) and getattr(encounters, "ctx", ()):
            tr_h_enc = tuple(encounters.ctx[int(i)] for i in tr_idx)
            va_h_enc = tuple(encounters.ctx[int(i)] for i in va_idx)
            if any(h.encounters is not None for h in tr_h_enc):
                if not encounters.rich and encounters.max_terms is None:
                    enc_mod = fit_encounter_features(tr_h_enc, mode=encounters.mode)
                else:
                    enc_mod = fit_encounter_features(
                        tr_h_enc, mode=encounters.mode, rich=encounters.rich, max_terms=encounters.max_terms
                    )
                if enc_mod.names:
                    ev_tr = enc_mod.support_values(tr_h_enc)
                    ev_va = enc_mod.support_values(va_h_enc)
                    for j, nm_e in enumerate(enc_mod.names):
                        if _EXCLUDED_ENC_AXIS_RE.search(str(nm_e)) is not None:
                            continue
                        enc_pair.append(("encounter", np.asarray(ev_tr[:, j], dtype=float), np.asarray(ev_va[:, j], dtype=float)))
        elif raw_enc_fallback:
            enc_pair = [(s, col[tr_idx], col[va_idx]) for s, col in raw_enc_fallback]

        # Strictly D_{-k}-only min-frequency filtering for ts_val_stats / text_num_val_stats (P0-02)
        oth_pair = [(s, col[tr_idx], col[va_idx]) for s, col in raw_manual]
        if cache is not None and cache.ctx_parsed is not None:
            for attr, idx, getter in (
                ("ts_val_stats", (0, 16), lambda p: p.ts_val_stats),
                ("text_num_val_stats", (0, 12), lambda p: p.text_num_val_stats),
            ):
                tr_p = [getter(cache.ctx_parsed[int(i)]) for i in tr_idx]
                va_p = [getter(cache.ctx_parsed[int(i)]) for i in va_idx]
                cnt = Counter(key for row in tr_p for key in row)
                min_cnt = max(16, 0.05 * n_tr)
                for name in sorted(cnt):
                    if cnt[name] < min_cnt:
                        continue
                    for j in idx:
                        xt = np.array([row[name][j] if name in row else np.nan for row in tr_p], dtype=float)
                        xv = np.array([row[name][j] if name in row else np.nan for row in va_p], dtype=float)
                        oth_pair.append((attr, xt, xv))

        # 1. Fold-local univariate monotone-prefix + finite-presence screen (alpha_uni = level)
        # Note (M2B-1): NEVER pass outer full-cohort e_oof here (would leak va_k through folds != k).
        p_enc = _build_dedup_univariate_axes(enc_pair, n_tr, base_min_run=base_mr) if enc_pair else []
        p_oth = _build_dedup_univariate_axes(oth_pair, n_tr, base_min_run=base_mr) if oth_pair else []
        pools = [p for p in (p_enc, p_oth) if p]
        fold_preds: list[dict] = []
        k_inc_k = base_mr
        if pools:
            sub_lvl = float(level) / float(len(pools))
            for pool in pools:
                g_res, _, _, _, _ = _scan_monotone_axis_pool(
                    pool, a_tr, n_va, e_oof=e_tr, floor=floor, level=sub_lvl
                )
                k_inc_k = max(k_inc_k, int(g_res["min_run"]))
                fold_preds.extend(g_res.get("predicates", []))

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
                for fam_lbl, g_fam in (("lexical", g_lex), ("factors", g_lat)):
                    if not g_fam:
                        continue
                    j_res, _ = _scan(
                        g_fam, meas_tr, a_tr, n_va, floor=floor, level=j_lvl, e_oof=e_tr, family_tag=fam_lbl
                    )
                    if j_res["hard"]:
                        fold_preds.extend(j_res.get("predicates", []))

        # 2b. R11 Track B: Fold-local cross-modal (encounter/modality-presence) x (manual/ts/numeric)
        # exact Bonferroni empty-prefix scan (strictly D_{-k}-only, swap-symmetric, time-scale invariant)
        if use_r11_positivity_wall_sharp and include_joint:
            m_gx = max(12, math.ceil(0.025 * n_tr))
            mod_pair_tr: list[tuple[str, np.ndarray, np.ndarray]] = []
            if study.histories_ctx is not None:
                tr_hc = [study.histories_ctx[int(i)] for i in tr_idx]
                va_hc = [study.histories_ctx[int(i)] for i in va_idx]
                for m_nm, m_fn in (
                    ("mod_notes", lambda h: 1.0 if h.notes else 0.0),
                    ("mod_labs", lambda h: 1.0 if h.labs else 0.0),
                    ("mod_vitals", lambda h: 1.0 if h.vitals else 0.0),
                    ("mod_pros", lambda h: 1.0 if h.pros else 0.0),
                    ("mod_enc", lambda h: 1.0 if h.encounters else 0.0),
                ):
                    mt_v = np.array([m_fn(h) for h in tr_hc], dtype=np.float64)
                    mv_v = np.array([m_fn(h) for h in va_hc], dtype=np.float64)
                    if float(np.min(mt_v)) < float(np.max(mt_v)):
                        mod_pair_tr.append((m_nm, mt_v, mv_v))
            enc_mod_pool = list(enc_pair) + mod_pair_tr
            if enc_mod_pool and oth_pair:
                g_em, _ = _build_xmodal_groups_from_axes(enc_mod_pool, n_tr, n_va, min_group=m_gx, max_groups=96)
                g_oth, _ = _build_xmodal_groups_from_axes(oth_pair, n_tr, n_va, min_group=m_gx, max_groups=96)

                def _to_meas(pairs_list):
                    ms = []
                    for src_m, xt_m, xv_m in pairs_list:
                        fin_m = xt_m[np.isfinite(xt_m)]
                        if len(fin_m) > 1 and float(np.min(fin_m)) < float(np.max(fin_m)):
                            ms.append((_rank_key(xt_m), src_m, xt_m, xv_m))
                    ms.sort(key=lambda r: r[0])
                    end_m = min(64, len(ms))
                    while 0 < end_m < len(ms) and ms[end_m - 1][0] == ms[end_m][0]:
                        end_m -= 1
                    return ms[:end_m]

                m_oth = _to_meas(oth_pair)
                m_em = _to_meas(enc_mod_pool)
                xm_pairs = [(lbl, g_l, m_l) for lbl, g_l, m_l in (("xmodal_em", g_em, m_oth), ("xmodal_oth", g_oth, m_em)) if g_l and m_l]
                if xm_pairs:
                    xm_lvl = float(joint_level) / float(len(xm_pairs))
                    for xm_lbl, g_l, m_l in xm_pairs:
                        xm_res, _ = _scan(
                            g_l, m_l, a_tr, n_va, floor=floor, level=xm_lvl, e_oof=e_tr, family_tag=xm_lbl
                        )
                        if xm_res["hard"]:
                            fold_preds.extend(xm_res.get("predicates", []))

        if fold_preds:
            u0_tr, u1_tr, u0_va, u1_va, _ = _fuse_arm_predicates(
                fold_preds, n_tr, n_va, k_inc=k_inc_k
            )

        fp0[ki] = (u0_tr, u0_va)
        fp1[ki] = (u1_tr, u1_va)
    return fp0, fp1


def fit_fold_local_positivity_partitions_full(
    study,
    cache,
    folds,
    *,
    encounters=None,
    prespecified_strata=None,
    fold_x_blocks=None,
    ov_margin: float = 0.05,
    floor: float = 0.08,
    level: float = 0.025,
    joint_level: float = 0.025,
    include_joint: bool = True,
    use_r11_positivity_wall_sharp: bool = False,
):
    """Single strictly D_{-k}-local positivity partition builder for Regime B (Audit #2a P0-02).

    For EVERY outer fold k independently, fits ALL positivity-violation predicates strictly on
    tr_k = (folds != k) and evaluates them on both tr_k and va_k (ZERO full-context treatment
    or preprocessing leakage, and preserves predicate provenance cleanly before unioning):
      1. Fold-local univariate monotone + joint lexical/factor rules (via ``fit_fold_local_positivity_partition``).
      2. Fold-local treatment-empty prespecified strata.
      3. Fold-local treatment-empty 1D/2D discrete manual cells (binomial Bonferroni screen).
      4. Fold-local treatment-empty lexical terms (binomial Bonferroni screen on tr_k CSR).
      5. Fold-local nested propensity & tail/quantile/clipping screens on strictly D_{-k}-fitted covariates.
    """
    from scipy import stats as sp_stats

    from .stratified_bounds import (
        _fit_ridge_logistic,
        _inner_oof_propensity,
        _prep_fold_x_from_pair,
    )

    a_all = np.asarray(study.A_ctx, dtype=np.int64).reshape(-1)
    fp0, fp1 = fit_fold_local_positivity_partition(
        study,
        cache,
        folds,
        e_oof=None,
        encounters=encounters,
        floor=floor,
        level=level,
        joint_level=joint_level,
        include_joint=include_joint,
        use_r11_positivity_wall_sharp=use_r11_positivity_wall_sharp,
    )

    ps_arr = None if prespecified_strata is None else np.asarray([str(v) for v in prespecified_strata], dtype=object)
    X_man = None if study.X_manual_ctx is None else np.asarray(study.X_manual_ctx, dtype=np.float64)
    csr_all = cache.ctx_csr.all_log_tf.tocsr() if (cache is not None and cache.ctx_csr is not None) else None

    for k in np.unique(folds):
        ki = int(k)
        tr_idx = np.flatnonzero(folds != k)
        va_idx = np.flatnonzero(folds == k)
        n_tr = tr_idx.size
        n_va = va_idx.size
        u0_tr, u0_va = fp0[ki][0].copy(), fp0[ki][1].copy()
        u1_tr, u1_va = fp1[ki][0].copy(), fp1[ki][1].copy()
        if n_tr < 16:
            fp0[ki] = (u0_tr, u0_va)
            fp1[ki] = (u1_tr, u1_va)
            continue
        a_tr = a_all[tr_idx]
        n1_tr_tot = int(np.sum(a_tr == 1))
        n0_tr_tot = n_tr - n1_tr_tot
        p1_cap = min(max(float(n1_tr_tot) / float(max(n_tr, 1)), 0.05), 0.90)
        p0_cap = min(max(float(n0_tr_tot) / float(max(n_tr, 1)), 0.05), 0.90)
        min_cell = max(12, math.ceil(0.03 * n_tr))

        def _empty_cell_hit(cnt: int, n0_c: int, n1_c: int, n_tests: int) -> tuple[bool, bool]:
            hit0 = False
            hit1 = False
            m_t = float(max(1, n_tests))
            if n0_c == 0 and cnt >= min_cell and cnt < n_tr:
                n1_rest = n1_tr_tot - n1_c
                n0_rest = n0_tr_tot
                p_cell = m_t * (p1_cap ** cnt)
                p_fish = float(sp_stats.fisher_exact([[n1_c, 0], [n1_rest, n0_rest]], alternative="greater").pvalue)
                if (m_t * p_fish < 1e-3 and p_cell < 1e-3) or (m_t * ((1.0 - floor) ** cnt) < 0.01):
                    hit0 = True
            if n1_c == 0 and cnt >= min_cell and cnt < n_tr:
                n1_rest = n1_tr_tot
                n0_rest = n0_tr_tot - n0_c
                p_cell = m_t * (p0_cap ** cnt)
                p_fish = float(sp_stats.fisher_exact([[0, n0_c], [n1_rest, n0_rest]], alternative="less").pvalue)
                if (m_t * p_fish < 1e-3 and p_cell < 1e-3) or (m_t * ((1.0 - floor) ** cnt) < 0.01):
                    hit1 = True
            return hit0, hit1

        # 2. Fold-local prespecified strata (strictly D_{-k}!)
        if ps_arr is not None:
            ps_tr = ps_arr[tr_idx]
            ps_va = ps_arr[va_idx]
            uniq_ps = sorted(set(ps_tr.tolist()))
            empty_mass_ps = 0.0
            for sv in uniq_ps:
                mt = ps_tr == sv
                cnt = int(np.sum(mt))
                if cnt > 0 and (int(np.sum(a_tr[mt] == 0)) == 0 or int(np.sum(a_tr[mt] == 1)) == 0):
                    empty_mass_ps += float(cnt) / float(n_tr)
            if empty_mass_ps >= 0.02:
                for sv in uniq_ps:
                    mt = ps_tr == sv
                    cnt = int(np.sum(mt))
                    if cnt <= 0:
                        continue
                    if int(np.sum(a_tr[mt] == 0)) == 0:
                        u0_tr |= mt
                        u0_va |= (ps_va == sv)
                    if int(np.sum(a_tr[mt] == 1)) == 0:
                        u1_tr |= mt
                        u1_va |= (ps_va == sv)

        # 3. Fold-local 1D/2D discrete manual cells (strictly D_{-k}!)
        if X_man is not None and X_man.ndim == 2 and X_man.shape[1] > 0:
            X_tr_m = X_man[tr_idx]
            X_va_m = X_man[va_idx]
            # Audit #2c P2-05C / Audit #2d-2e P1-04D: Exact finite-value discrete partition
            # canonicalization WITHOUT 6-decimal rounding (strictly D_{-k}-only!).
            # Any injective relabeling (e.g. [0,1,2] <-> [0,1,1e7], complements x <-> 1-x,
            # sign flips, affine rescaling) maps to the exact bit-identical (canon_t, canon_v).
            dedup_groups: dict[bytes, list[tuple[np.ndarray, np.ndarray]]] = {}
            for j in range(X_tr_m.shape[1]):
                col_t = X_tr_m[:, j]
                fin_t = np.isfinite(col_t)
                if int(np.sum(fin_t)) < min_cell:
                    continue
                vals_t = np.where(col_t[fin_t] == 0.0, 0.0, col_t[fin_t])
                u_raw = np.unique(vals_t)
                if 2 <= len(u_raw) <= 8:
                    col_v = X_va_m[:, j]
                    fin_v = np.isfinite(col_v)
                    # Canonical training partition IDs (0..L-1 by first finite appearance on tr_idx; -1 for NaN)
                    lvl_map: dict[float, int] = {}
                    canon_t = np.full(col_t.shape[0], -1, dtype=np.int8)
                    for r_i in np.flatnonzero(fin_t):
                        lv_f = 0.0 if float(col_t[r_i]) == 0.0 else float(col_t[r_i])
                        cid = lvl_map.get(lv_f)
                        if cid is None:
                            cid = len(lvl_map)
                            lvl_map[lv_f] = cid
                        canon_t[r_i] = cid
                    canon_v = np.full(col_v.shape[0], -1, dtype=np.int8)
                    for r_i in np.flatnonzero(fin_v):
                        lv_v = 0.0 if float(col_v[r_i]) == 0.0 else float(col_v[r_i])
                        cid = lvl_map.get(lv_v)
                        if cid is not None:
                            canon_v[r_i] = cid
                    dedup_groups.setdefault(canon_t.tobytes(), []).append((canon_t, canon_v))

            disc_cols: list[tuple[int, np.ndarray, np.ndarray]] = []
            for k_idx, k_bytes in enumerate(sorted(dedup_groups.keys())):
                grp_d = dedup_groups[k_bytes]
                ct0 = grp_d[0][0]
                cv0 = grp_d[0][1].copy()
                if len(grp_d) > 1:
                    # Permutation-invariant consensus on validation rows (identical for all exact/relabelled/complement copies)
                    for _, cv_other in grp_d[1:]:
                        cv0 = np.where(cv0 == cv_other, cv0, np.int8(-1))
                disc_cols.append((k_idx, ct0.astype(np.float64), cv0.astype(np.float64)))

            if disc_cols:
                cands_1d: list[tuple[np.ndarray, np.ndarray]] = []
                for _, nt, nv in disc_cols:
                    for lv in np.unique(nt[nt >= 0]):
                        mt = nt == lv
                        if int(np.sum(mt)) >= min_cell:
                            cands_1d.append((mt, nv == lv))
                m_1d = max(1, 2 * len(cands_1d))
                for mt, mv in cands_1d:
                    cnt = int(np.sum(mt))
                    n0_c = int(np.sum(a_tr[mt] == 0))
                    h0, h1 = _empty_cell_hit(cnt, n0_c, cnt - n0_c, m_1d)
                    if h0:
                        u0_tr |= mt
                        u0_va |= mv
                    if h1:
                        u1_tr |= mt
                        u1_va |= mv
                if len(disc_cols) >= 2:
                    # Audit #2b P0-05B / Audit #2e P1-04D: Permutation-invariant, treatment-swap-symmetric,
                    # injective-relabeling-invariant candidate budget (zero positional [:16] truncation;
                    # centered one-hot partition Gram / spectral SVD summary for genuinely distinct
                    # over-budget tied classes, preserving balanced 50/50 binary features cleanly!).
                    _MAX_2D_DISC_COLS = 48
                    if len(disc_cols) <= _MAX_2D_DISC_COLS:
                        dc_top = list(disc_cols)
                    else:
                        p_tr_global = float(np.mean(a_tr == 1))
                        scored_dc: list[tuple[float, int, tuple[int, np.ndarray, np.ndarray]]] = []
                        for idx_dc, item_dc in enumerate(disc_cols):
                            _, nt_sc, _ = item_dc
                            best_sc = 0.0
                            for lv_sc in np.unique(nt_sc[nt_sc >= 0]):
                                m_sc = nt_sc == lv_sc
                                cnt_sc = int(np.sum(m_sc))
                                if cnt_sc < min_cell:
                                    continue
                                dev_sc = abs(float(np.mean(a_tr[m_sc] == 1)) - p_tr_global) * math.sqrt(float(cnt_sc))
                                if dev_sc > best_sc:
                                    best_sc = dev_sc
                            scored_dc.append((round(best_sc, 10), idx_dc, item_dc))
                        scored_dc.sort(key=lambda t: (-t[0], t[1]))
                        # Partition into tied equivalence classes; never split a tied class by column index.
                        dc_top = []
                        pos_sc = 0
                        n_sc_all = len(scored_dc)
                        while pos_sc < n_sc_all:
                            val_grp = scored_dc[pos_sc][0]
                            end_grp = pos_sc + 1
                            while end_grp < n_sc_all and abs(scored_dc[end_grp][0] - val_grp) <= 1e-10:
                                end_grp += 1
                            grp_items = [scored_dc[r][2] for r in range(pos_sc, end_grp)]
                            if len(dc_top) + len(grp_items) <= _MAX_2D_DISC_COLS:
                                dc_top.extend(grp_items)
                            elif len(dc_top) == 0 and len(grp_items) <= 64:
                                dc_top.extend(grp_items)
                                break
                            else:
                                # Centered one-hot partition Gram / spectral SVD summary (P1-04D):
                                # 100% invariant to column reversal, duplicates, complements, half-complements,
                                # arbitrary injective level recodings, row permutation, and A <-> 1 - A.
                                if len(dc_top) < _MAX_2D_DISC_COLS and len(grp_items) >= 2:
                                    n_t_g = int(tr_idx.size)
                                    n_v_g = int(va_idx.size)
                                    h_tr_blks: list[np.ndarray] = []
                                    h_va_blks: list[np.ndarray] = []
                                    any_obs_t = np.zeros(n_t_g, dtype=bool)
                                    any_obs_v = np.zeros(n_v_g, dtype=bool)
                                    for _, ct_g, cv_g in grp_items:
                                        fin_g = ct_g >= 0
                                        u_g = np.unique(ct_g[fin_g])
                                        if u_g.size < 2:
                                            continue
                                        any_obs_t |= fin_g
                                        fin_vg = cv_g >= 0
                                        any_obs_v |= fin_vg
                                        L_g = int(u_g.size)
                                        ht = np.zeros((n_t_g, L_g), dtype=np.float64)
                                        hv = np.zeros((n_v_g, L_g), dtype=np.float64)
                                        n_fin_g = float(max(int(np.sum(fin_g)), 1))
                                        for col_l, lv_g in enumerate(u_g.tolist()):
                                            pi_l = float(np.sum(ct_g == lv_g)) / n_fin_g
                                            ht[fin_g, col_l] = (ct_g[fin_g] == lv_g).astype(np.float64) - pi_l
                                            hv[fin_vg, col_l] = (cv_g[fin_vg] == lv_g).astype(np.float64) - pi_l
                                        fnorm = float(np.linalg.norm(ht, ord="fro"))
                                        if math.isfinite(fnorm) and fnorm > 1e-12:
                                            h_tr_blks.append(ht / fnorm)
                                            h_va_blks.append(hv / fnorm)
                                    if h_tr_blks:
                                        scale_m = 1.0 / math.sqrt(float(len(h_tr_blks)))
                                        H_tr = np.hstack(h_tr_blks) * scale_m
                                        H_va = np.hstack(h_va_blks) * scale_m
                                        try:
                                            U_s, s_s, Vt_s = np.linalg.svd(H_tr, full_matrices=False)
                                        except np.linalg.LinAlgError:
                                            U_s = np.zeros((n_t_g, 0), dtype=np.float64)
                                            s_s = np.zeros(0, dtype=np.float64)
                                            Vt_s = np.zeros((0, H_tr.shape[1]), dtype=np.float64)
                                        if s_s.size > 0 and float(s_s[0]) > 1e-12:
                                            is_simple = bool(
                                                s_s.size == 1 or (float(s_s[0] - s_s[1]) > 1e-8 * float(s_s[0]))
                                            )
                                            if is_simple:
                                                # Project BOTH tr and va through the identical Vt[0]/s[0] operator
                                                # so identical feature rows never diverge by float64 ULP roundoff!
                                                sc_t = (H_tr @ Vt_s[0]) / float(s_s[0])
                                                sc_v = (H_va @ Vt_s[0]) / float(s_s[0])
                                                # Row-permutation-invariant canonical sign orientation
                                                obs_s = sc_t[any_obs_t]
                                                s_min = float(np.min(obs_s)) if obs_s.size else 0.0
                                                s_max = float(np.max(obs_s)) if obs_s.size else 0.0
                                                flip_s = False
                                                if abs(s_min) > abs(s_max) + 1e-12:
                                                    flip_s = True
                                                elif abs(abs(s_min) - abs(s_max)) <= 1e-12:
                                                    s3 = float(np.sum(obs_s * obs_s * obs_s)) if obs_s.size else 0.0
                                                    if s3 < -1e-12:
                                                        flip_s = True
                                                    elif abs(s3) <= 1e-12:
                                                        nz_s = np.flatnonzero(np.abs(sc_t) > 1e-10)
                                                        if nz_s.size > 0 and float(sc_t[int(nz_s[0])]) < 0.0:
                                                            flip_s = True
                                                if flip_s:
                                                    sc_t = -sc_t
                                                    sc_v = -sc_v
                                                sc_scale = max(float(np.max(np.abs(sc_t[any_obs_t]))) if obs_s.size else 0.0, 1e-12)
                                                sc_t = np.where(np.abs(sc_t) <= 1e-10 * sc_scale, 0.0, sc_t)
                                                sc_v = np.where(np.abs(sc_v) <= 1e-10 * sc_scale, 0.0, sc_v)
                                                # 1. Exact centered spectral sign bisection
                                                bt_s = np.where(any_obs_t, (sc_t >= 0.0).astype(np.float64), -1.0)
                                                bv_s = np.where(any_obs_v, (sc_v >= 0.0).astype(np.float64), -1.0)
                                                if (
                                                    int(np.sum(bt_s == 0.0)) >= min_cell
                                                    and int(np.sum(bt_s == 1.0)) >= min_cell
                                                ):
                                                    dc_top.append((-1 - 2 * pos_sc, bt_s, bv_s))
                                            else:
                                                # Tied leading eigenspace: exact O(r)-invariant spectral leverage
                                                r_tie = int(np.sum(s_s >= float(s_s[0]) * (1.0 - 1e-8)))
                                                r_tie = max(1, min(r_tie, int(U_s.shape[1])))
                                                proj_t = (H_tr @ Vt_s[:r_tie].T) / float(s_s[0])
                                                proj_v = (H_va @ Vt_s[:r_tie].T) / float(s_s[0])
                                                sc_t = np.sum(proj_t ** 2, axis=1)
                                                sc_v = np.sum(proj_v ** 2, axis=1)
                                            # 2. Gap-midpoint 4-quartile spectral binning (never splits an atom on 1-ULP roundoff!)
                                            if len(dc_top) < _MAX_2D_DISC_COLS and int(np.sum(any_obs_t)) >= min_cell:
                                                obs_vals = np.sort(sc_t[any_obs_t])
                                                obs_span = max(float(obs_vals[-1] - obs_vals[0]), 1e-12) if obs_vals.size >= 2 else 1e-12
                                                gap_eps = 1e-10 * obs_span
                                                mid_edges: list[float] = []
                                                for q_p in (0.25, 0.50, 0.75):
                                                    qv = float(np.quantile(obs_vals, q_p))
                                                    lo_part = obs_vals[obs_vals < qv - gap_eps]
                                                    hi_part = obs_vals[obs_vals >= qv - gap_eps]
                                                    if lo_part.size > 0 and hi_part.size > 0:
                                                        me = 0.5 * (float(lo_part[-1]) + float(hi_part[0]))
                                                        if not mid_edges or me > mid_edges[-1] + gap_eps:
                                                            mid_edges.append(me)
                                                if mid_edges:
                                                    edges = np.asarray(mid_edges, dtype=np.float64)
                                                    bin_t = np.where(
                                                        any_obs_t,
                                                        np.searchsorted(edges, sc_t, side="right").astype(np.float64),
                                                        -1.0,
                                                    )
                                                    bin_v = np.where(
                                                        any_obs_v,
                                                        np.searchsorted(edges, sc_v, side="right").astype(np.float64),
                                                        -1.0,
                                                    )
                                                    n_bins_obs = len(np.unique(bin_t[bin_t >= 0]))
                                                    if n_bins_obs >= (3 if is_simple else 2):
                                                        dc_top.append((-2 - 2 * pos_sc, bin_t, bin_v))
                                break
                            pos_sc = end_grp
                    cands_2d: list[tuple[np.ndarray, np.ndarray]] = []
                    for i1 in range(len(dc_top)):
                        _, nt1, nv1 = dc_top[i1]
                        l1s = np.unique(nt1[nt1 >= 0])
                        for i2 in range(i1 + 1, len(dc_top)):
                            _, nt2, nv2 = dc_top[i2]
                            l2s = np.unique(nt2[nt2 >= 0])
                            for lv1 in l1s:
                                m1t = nt1 == lv1
                                if int(np.sum(m1t)) < min_cell:
                                    continue
                                m1v = nv1 == lv1
                                for lv2 in l2s:
                                    mt = m1t & (nt2 == lv2)
                                    if int(np.sum(mt)) >= min_cell:
                                        cands_2d.append((mt, m1v & (nv2 == lv2)))
                    m_2d = max(1, 2 * len(cands_2d))
                    for mt, mv in cands_2d:
                        cnt = int(np.sum(mt))
                        n0_c = int(np.sum(a_tr[mt] == 0))
                        h0, h1 = _empty_cell_hit(cnt, n0_c, cnt - n0_c, m_2d)
                        if h0:
                            u0_tr |= mt
                            u0_va |= mv
                        if h1:
                            u1_tr |= mt
                            u1_va |= mv

        # 4. Fold-local treatment-empty lexical terms (strictly D_{-k}!)
        if csr_all is not None and csr_all.shape[1] > 0:
            c_tr = csr_all[tr_idx].tocsc()
            c_va = csr_all[va_idx].tocsc()
            nnz_tr = np.diff(c_tr.indptr)
            cand_j = np.flatnonzero(nnz_tr >= min_cell)
            m_lex = max(1, 2 * int(cand_j.size))
            for jt in cand_j.tolist():
                rows_j = c_tr.indices[c_tr.indptr[jt] : c_tr.indptr[jt + 1]]
                cnt = int(rows_j.size)
                n0_c = int(np.sum(a_tr[rows_j] == 0))
                h0, h1 = _empty_cell_hit(cnt, n0_c, cnt - n0_c, m_lex)
                if h0:
                    u0_tr[rows_j] = True
                    v_rows = c_va.indices[c_va.indptr[jt] : c_va.indptr[jt + 1]]
                    if v_rows.size > 0:
                        u0_va[v_rows] = True
                if h1:
                    u1_tr[rows_j] = True
                    v_rows = c_va.indices[c_va.indptr[jt] : c_va.indptr[jt + 1]]
                    if v_rows.size > 0:
                        u1_va[v_rows] = True

        # 5. Fold-local nested propensity & tail/quantile/clipping screens on strictly D_{-k}-fitted covariates
        if fold_x_blocks is not None and ki in fold_x_blocks:
            X_tr_f, X_va_f, bs_f = fold_x_blocks[ki]
            Zt_p, Zv_p = _prep_fold_x_from_pair(X_tr_f, X_va_f, block_slices=bs_f)
            if Zt_p.shape[1] > 0 and int(np.sum(a_tr == 0)) >= 5 and int(np.sum(a_tr == 1)) >= 5:
                e_tr_in = np.clip(_inner_oof_propensity(Zt_p, (a_tr == 1).astype(np.float64), l2=3.0), 1e-4, 1.0 - 1e-4)
                e_tr_full = np.clip(_fit_ridge_logistic(Zt_p, (a_tr == 1).astype(np.float64), Zt_p, l2=3.0), 1e-4, 1.0 - 1e-4)
                e_va_full = np.clip(_fit_ridge_logistic(Zt_p, (a_tr == 1).astype(np.float64), Zv_p, l2=3.0), 1e-4, 1.0 - 1e-4) if n_va > 0 else np.zeros(0, dtype=np.float64)

                # Quantile tail zero-arm screen strictly on inner-OOF e_tr_in -> threshold applied via tr-fitted model
                e_q_grid = (
                    (0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.16, 0.12, 0.08, 0.06, 0.04)
                    if use_r11_positivity_wall_sharp
                    else (0.04, 0.06, 0.08, 0.12, 0.16, 0.20)
                )
                m_eq = 2 * len(e_q_grid)
                for q_p in e_q_grid:
                    thr_hi = float(np.quantile(e_tr_in, 1.0 - q_p))
                    m_hi = e_tr_in >= thr_hi - 1e-12
                    n_hi = int(np.sum(m_hi))
                    if (
                        n_hi >= 15
                        and n_hi < n_tr
                        and (float(n_hi) / float(n_tr)) >= 0.03
                        and int(np.sum(a_tr[m_hi] == 0)) == 0
                        and float(np.mean(e_tr_in[m_hi])) >= 0.85
                        and (float(m_eq) * ((1.0 - 0.05) ** n_hi) < 0.01)
                    ):
                        u0_tr |= e_tr_full >= thr_hi - 1e-12
                        u0_va |= e_va_full >= thr_hi - 1e-12
                        break
                for q_p in e_q_grid:
                    thr_lo = float(np.quantile(e_tr_in, q_p))
                    m_lo = e_tr_in <= thr_lo + 1e-12
                    n_lo = int(np.sum(m_lo))
                    if (
                        n_lo >= 15
                        and n_lo < n_tr
                        and (float(n_lo) / float(n_tr)) >= 0.03
                        and int(np.sum(a_tr[m_lo] == 1)) == 0
                        and float(np.mean(e_tr_in[m_lo])) <= 0.15
                        and (float(m_eq) * ((1.0 - 0.05) ** n_lo) < 0.01)
                    ):
                        u1_tr |= e_tr_full <= thr_lo + 1e-12
                        u1_va |= e_va_full <= thr_lo + 1e-12
                        break

                # Clipped-tail / severe overlap collapse strictly on inner-OOF e_tr_in
                at_lo_in = e_tr_in <= ov_margin
                at_hi_in = e_tr_in >= 1.0 - ov_margin
                n_lo_c = int(np.sum(at_lo_in))
                n_hi_c = int(np.sum(at_hi_in))
                if n_lo_c >= 12 and int(np.sum(a_tr[at_lo_in] == 1)) == 0:
                    u1_tr |= e_tr_full <= ov_margin
                    u1_va |= e_va_full <= ov_margin
                if n_hi_c >= 12 and int(np.sum(a_tr[at_hi_in] == 0)) == 0:
                    u0_tr |= e_tr_full >= 1.0 - ov_margin
                    u0_va |= e_va_full >= 1.0 - ov_margin
                ov_m_in = float(np.mean((e_tr_in > ov_margin) & (e_tr_in < 1.0 - ov_margin)))
                if ov_m_in < 0.50:
                    u1_tr |= e_tr_full <= ov_margin
                    u1_va |= e_va_full <= ov_margin
                    u0_tr |= e_tr_full >= 1.0 - ov_margin
                    u0_va |= e_va_full >= 1.0 - ov_margin

            # 6. R11 Track B: Strictly D_{-k}-local exact swap-symmetric positivity CART tree
            if use_r11_positivity_wall_sharp:
                t0_tr, t0_va, t1_tr, t1_va = _step6_fold_local_sym_pos_tree(X_tr_f, X_va_f, a_tr)
                u0_tr |= t0_tr
                u0_va |= t0_va
                u1_tr |= t1_tr
                u1_va |= t1_va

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
    family_tag="joint",
):
    """Familywise bound for empty prefixes under independent assignments (M1e P1-D03 predicate contract)."""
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
    predicates: list[dict] = []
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
        "predicates": predicates,
    }
    if not family:
        return result, warn
    min_run = math.ceil(math.log(level / family) / math.log1p(-floor))
    result.update(min_run=min_run, n_groups=len(groups), n_measurements=len(axes))
    if min_run > max(np.count_nonzero(g[0]) for g in groups):
        return result, warn
    masks = np.column_stack([g[0] for g in groups])
    n1_tot = int(np.sum(assignment == 1))
    n0_tot = n - n1_tot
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
        same_tot = n1_tot if int(missing) == 0 else n0_tot
        p_hyp = float(hypergeom.sf(size - 1, n, same_tot, size))
        rule_id = f"{family_tag}:{source}:g{index}:arm{int(missing)}"
        predicates.append(
            {
                "arm_missing": int(missing),
                "mask_ctx": np.asarray(rows, dtype=bool).tolist(),
                "mask_q": np.asarray(q_matched, dtype=bool).tolist(),
                "k_count": int(size),
                "hypergeom_p": p_hyp,
                "rule_id": rule_id,
                "mask_hash": _position_preserving_mask_hash(rows, rule_id),
            }
        )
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
    query_rules_out=None,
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
    lexical, w1 = _scan(groups, axes, study.A_ctx, study.n_q, level=level_joint, e_oof=e_oof, family_tag="lexical")
    factors, w2 = _scan(latent, axes, study.A_ctx, study.n_q, level=level_joint, e_oof=e_oof, family_tag="factors")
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
            rules_spec_out=query_rules_out,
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
            "min_run": max(24, math.ceil(0.04 * n)),
            "context_rows": 0,
            "localized_rows": 0,
            "ambiguous_rows": 0,
            "query_localized": w_uni.tolist(),
            "query_ambiguous": amb_uni.tolist(),
            "strongest": None,
            "predicates": [],
        }
    # M1e P1-D03: Deterministic pooled incremental fusion of hard joint + univariate predicates
    all_hard_preds: list[dict] = []
    if lexical["hard"]:
        all_hard_preds.extend(lexical.get("predicates", []))
    if factors["hard"]:
        all_hard_preds.extend(factors.get("predicates", []))
    if uni_diag["hard"]:
        all_hard_preds.extend(uni_diag.get("predicates", []))

    n_min_inc = max(24, math.ceil(0.04 * n))
    k_inc = int(uni_diag.get("min_run", n_min_inc)) if int(uni_diag.get("n_axes", 0)) >= 1 else n_min_inc
    if all_hard_preds:
        ctx_arm0, ctx_arm1, fused_q0, fused_q1, accepted_preds = _fuse_arm_predicates(
            all_hard_preds, n, study.n_q, k_inc=k_inc
        )
        localized = fused_q0 | fused_q1
    else:
        accepted_preds = []
        localized = w1 | w2 | w_uni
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
    possible = (
        np.asarray(lexical["query_ambiguous"], bool)
        | np.asarray(factors["query_ambiguous"], bool)
        | amb_uni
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
        "predicates": [
            {
                "arm_missing": int(p["arm_missing"]),
                "mask_ctx": list(p["mask_ctx"]),
                "mask_q": list(p["mask_q"]),
                "k_count": int(p["k_count"]),
                "hypergeom_p": float(p["hypergeom_p"]),
                "rule_id": str(p["rule_id"]),
            }
            for p in accepted_preds
        ],
    }
    if run_uni:
        out["univariate_monotone"] = uni_diag
    return out, localized
