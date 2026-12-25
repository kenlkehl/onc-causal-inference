"""Paired population, conditional-effect, release and support measures for Round 7.

No fitting functions or law imports. Measure population ATE against population
truth, never against the observed query mix. Preserve incomplete denominators.
"""

from __future__ import annotations

import csv
import dataclasses
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from scripts.swarm.round7_evidence import DOC, dump
from scripts.swarm.round7_factual import (
    METHODS,
    ROOT,
    SETTINGS,
    canonical,
    fingerprint,
    require,
    sha,
)

EPS = 1e-10
ENDPOINTS = {
    "adjustment": ({"null", "powered", "weak"}, "scaled_abs_ate"),
    "heterogeneity": ({"powered"}, "scaled_pehe"),
    "control_adjustment": ({"control"}, "scaled_abs_ate"),
    "control_heterogeneity": ({"control"}, "scaled_pehe"),
}


def _rmse(d):
    return float(np.sqrt(np.mean(np.asarray(d) ** 2)))


def _centered(x):
    # Preserve exact constancy even for large decimal offsets.
    x = np.asarray(x, dtype=float)
    shifted = x - x[0]
    return shifted - shifted.mean()


def _mask(x, n, default=False):
    if x is None:
        return np.full(n, default, dtype=bool)
    v = np.asarray(x)
    require(v.dtype == bool and v.shape == (n,), "Invalid support mask")
    return v


def _warnings(p, n):
    extra = p.extra
    treatment = ~_mask(extra.get("query_positivity_supported"), n, True)
    follow = _mask(extra.get("followup_unsupported_query_mask"), n)
    require(
        not np.any(
            (
                _mask(extra.get("query_joint_warning"), n)
                | _mask(extra.get("query_empty_pair_warning"), n)
            )
            & ~treatment
        ),
        "Assignment warning missing from combined treatment mask",
    )
    ambiguous = np.zeros(n, dtype=bool)
    joint = extra.get("support_screen") or {}
    sources = [(extra.get("followup_support") or {}, follow)]
    families = [joint.get(name, {}) for name in ("factors", "lexical")]
    if "query_joint_advisory" in extra or "query_localized" in joint:
        # After retirement the two joint subfamilies distinguish definite
        # matches from unresolved text. Only a definite match is a warning.
        direct = np.zeros(n, dtype=bool)
        advisory = np.zeros(n, dtype=bool)
        for family in families:
            d = _mask(family.get("query_localized"), n)
            u = _mask(family.get("query_ambiguous"), n)
            require(not np.any(d & u), "Conflicting joint assignment evidence")
            direct |= d
            advisory |= u
        advisory &= ~direct
        for key, field, expected in (
            ("query_joint_warning", "query_localized", direct),
            ("query_joint_advisory", "query_ambiguous", advisory),
        ):
            require(
                extra.get(key) is not None
                and joint.get(field) is not None
                and np.array_equal(_mask(extra[key], n), expected)
                and np.array_equal(_mask(joint[field], n), expected),
                "Inconsistent joint assignment summary",
            )
    else:
        # Preserve the original, stricter union contract for older files.
        sources.extend((family, treatment) for family in families)
    for source, flag in sources:
        possible = _mask(source.get("query_ambiguous"), n)
        require(not np.any(possible & ~flag), "Inconsistent uncertain warning")
        ambiguous |= possible
    return treatment, follow, ambiguous


def _components(p):
    d = p.extra

    def weight(container, model):
        x = (d.get(container) or {}).get(model)
        return None if x is None else float(x)

    activity = d.get("fold_activity") or []
    phrase = d.get("phrase_adjustment") or []
    followup = d.get("followup_support") or {}
    forest_reasons = [
        x["reason"]
        for x in d.get("fallbacks", [])
        if x.get("candidate") == "causal_forest"
    ]
    return {
        "outer_fits": len(activity),
        "postfit_numeric_folds": sum(r["numeric_columns"] > 0 for r in activity),
        "sparse_prior_folds": sum(r["sparse_prior_r"] is not None for r in activity),
        "sparse_prior_positive": sum(
            (r["sparse_prior_r"] or 0) > 1e-8 for r in activity
        ),
        "positive_effect_attenuation_folds": sum(
            r["effect_attenuation"] > 0 for r in activity
        ),
        "sparse_assignment_folds": sum(
            r.get("e_sparse_propensity") is not None for r in activity
        ),
        "sparse_assignment": weight("prop_weights", "e_sparse_propensity"),
        "phrase_folds": len(phrase),
        "phrase_fit_folds": sum(f.get("fitted", False) for f in phrase),
        "balance_folds": sum(f.get("balance_enabled", False) for f in phrase),
        "assignment_extra_columns": sum(
            f.get("assignment_extra_columns", 0) for f in phrase
        ),
        "transport_folds": sum(int(f["transfer_enabled"]) for f in phrase),
        # These counts are of fold-by-row projections. A query can appear once
        # in each outer fold. Each context row is evaluated once out of fold.
        "transport_validation": sum(f["transported_validation"] for f in phrase),
        "transport_query": sum(f["transported_query"] for f in phrase),
        "phrase_assignment": weight("prop_weights", "e_phrase"),
        "phrase_arm0": weight("outcome_arm0_weights", "m_phrase"),
        "phrase_arm1": weight("outcome_arm1_weights", "m_phrase"),
        "sparse_effect": weight("cate_weights", "sparse_score_r"),
        "sparse_prior": weight("cate_weights", "sparse_prior_r"),
        "causal_forest": weight("cate_weights", "causal_forest"),
        "forest_fallbacks": len(forest_reasons),
        "forest_errors": sum(
            str(reason).startswith("exception:") for reason in forest_reasons
        ),
        "assignment_screen": bool((d.get("support_screen") or {}).get("active")),
        "assignment_trigger": bool((d.get("support_screen") or {}).get("hard")),
        "followup_screen": bool(followup.get("active")),
        "followup_trigger": bool(followup.get("n_hits")),
        "followup_timing_tests": followup.get("n_timing_tests", 0),
        "followup_warnings": followup.get("n_warning_queries", 0),
        "followup_ties": followup.get("withdrawal_ties"),
        "followup_fallback": followup.get("fallback_reason"),
        "neural_text": bool(d.get("neural_text_active")),
        "numeric_prepared": bool((d.get("numeric_preparation") or {}).get("active")),
        "numeric_folds": int(d.get("n_folds_using_neural_numeric", 0)),
        "fallbacks": len(d.get("fallbacks", [])),
    }


def _oof(p, t):
    md = t.metadata
    arrays = p.extra.get("_oof_audit_arrays") or {}
    result = {}
    if arrays and all(k in md for k in ("true_prop_ctx", "true_y0_ctx", "true_y1_ctx")):
        for key in ("true_prop_ctx", "true_y0_ctx", "true_y1_ctx"):
            require(
                np.shape(md[key]) == (t.n_ctx,) and np.isfinite(md[key]).all(),
                "Invalid OOF reference shape",
            )
        dp = arrays["e_oof"] - np.asarray(md["true_prop_ctx"])
        d0 = arrays["mu0_oof"] - np.asarray(md["true_y0_ctx"])
        d1 = arrays["mu1_oof"] - np.asarray(md["true_y1_ctx"])
        result = {"oof_prop_rmse": _rmse(dp), "oof_arm_rmse": _rmse([d0, d1])}
    return result


def _drift(s, p, t):
    """Descriptive algebra on fitted, pre-targeting out-of-fold predictions.

    Do not substitute an observed follow-up time for a censoring-adjusted
    outcome. A structural failure or unavailable context truth has no entry.
    """
    md = t.metadata
    arrays = p.extra.get("_oof_audit_arrays") or {}
    if (
        not arrays
        or s.outcome_type == "rmst"
        or not md.get("identifiable", True)
        or not all(k in md for k in ("true_prop_ctx", "true_y0_ctx", "true_y1_ctx"))
    ):
        return {}
    e, q = np.asarray(md["true_prop_ctx"]), np.asarray(arrays["e_oof"])
    require(
        np.all((e >= 0) & (e <= 1)) and np.all((q > 0) & (q < 1)),
        "Invalid reference probability",
    )
    z = np.zeros(s.n_ctx)
    terms = {
        k: z.copy()
        for k in (
            "plugin",
            "aipw",
            "product",
            "assignment",
            "outcome",
            "inverse_product",
        )
    }
    errors = []
    for arm in (0, 1):
        sign = 2 * arm - 1
        true = np.asarray(md[f"true_y{arm}_ctx"])
        m = np.asarray(arrays[f"mu{arm}_oof"])
        error = m - true
        errors.append(error)
        ind = np.asarray(s.A_ctx == arm, dtype=float)
        prob = e if arm else (1 - e)
        estimated = q if arm else (1 - q)
        w = np.clip(np.asarray(arrays[f"alpha{arm}_oof"]), 1.0, 50.0)
        terms["plugin"] += sign * m
        terms["aipw"] += sign * ind * w * (s.Y_ctx - m)
        terms["product"] += sign * (1.0 - prob * w) * error
        terms["assignment"] += sign * (prob - ind) * w * error
        terms["outcome"] += sign * ind * w * (s.Y_ctx - true)
        terms["inverse_product"] += sign * (1.0 - prob / estimated) * error
    # Subtract the two initial arm predictions before adding the residual.
    # Otherwise a large common location can round away a small correction.
    terms["aipw"] += terms["plugin"]
    true_effect = np.asarray(md["true_y1_ctx"]) - np.asarray(md["true_y0_ctx"])
    np.testing.assert_allclose(
        terms["aipw"] - true_effect,
        terms["product"] + terms["assignment"] + terms["outcome"],
        rtol=1e-9,
        atol=1e-9 * max(1.0, float(t.outcome_scale)),
    )
    den = e * (1.0 - e) + (e - q) ** 2
    local = (q - e) * ((1.0 - q) * errors[0] + q * errors[1]) / den
    return {
        "context_mix": float(true_effect.mean() - t.ate_pop),
        "pre_plugin": float(terms["plugin"].mean()),
        "pre_aipw": float(terms["aipw"].mean()),
        "weight_product": float(terms["product"].mean()),
        "inverse_product": float(terms["inverse_product"].mean()),
        "assignment_residual": float(terms["assignment"].mean()),
        "outcome_residual": float(terms["outcome"].mean()),
        "targeting_difference": float(p.ate - terms["aipw"].mean()),
        "r_loss_drift": float(local.mean()),
        "r_loss_drift_sd": float(local.std()),
    }


def cell(info, s, t, method, p):
    """Original unit metrics include every returned point, including advisories."""
    e = p.extra
    held = bool(e["point_estimate_withheld"])
    advisory = bool(e["abstained"] and not held)
    ident = info["group"] != "structural"
    centered_truth = _centered(t.cate_q)
    null = bool(t.is_exact_zero_effect and ident)
    scale = float(t.outcome_scale)
    tr, follow, ambiguous = _warnings(p, s.n_q)
    warn = tr | follow
    missing = _mask(t.metadata["unsupported_q_mask"], s.n_q)
    # Retain the specified combined flag, plus a mechanism-specific check.
    # Warnings about unavailable treatment need not locate follow-up failures.
    assignment_gap = not ident and bool(
        t.metadata.get("structural_positivity_violation", False)
    )
    followup_gap = not ident and bool(
        t.metadata.get("structural_followup_violation", False)
    )
    relevant = tr if assignment_gap else follow if followup_gap else np.zeros_like(warn)
    bound = (e.get("identification_bounds") or {}).get("manski_ate_bound")
    compatible = t.metadata.get("manski_ate_bounds") if not ident else None
    contained = None
    covers_truth = None
    if not ident:
        contained = bool(
            bound is not None
            and bound[0] <= compatible[0] + EPS
            and bound[1] >= compatible[1] - EPS
        )
    if bound is not None:
        covers_truth = bool(bound[0] - EPS <= t.ate_pop <= bound[1] + EPS)
    row = {
        "law": info["law"],
        "family": info["family"],
        "group": info["group"],
        "draw": info["draw"],
        "key": info["key"],
        "method": method,
        "outcome": s.outcome_type,
        "n": s.n_ctx,
        "q": s.n_q,
        "scale": scale,
        "null": null,
        "identifiable": ident,
        "ate_target": float(t.ate_pop),
        "query_ate_target": float(t.ate_query),
        "true_sd": float(np.sqrt(np.mean(centered_truth**2))),
        "reference_sd": t.metadata.get("true_cate_sd_ref"),
        "oracle_signal": t.metadata.get("z_robinson_1d_ref"),
        "naive_bias": t.metadata.get("naive_bias_pop"),
        "eif_se": float(t.eif_se_n) if ident else None,
        "released": not held,
        "advisory": advisory,
        "withheld": held,
        "joint_eligible": ident and not bool(e["abstained"]),
        "reason": e.get("abstention_reason"),
        "compatible_lo": None if ident else compatible[0],
        "compatible_hi": None if ident else compatible[1],
        "bound_lo": None if bound is None else bound[0],
        "bound_hi": None if bound is None else bound[1],
        "contains_range": contained,
        "bound_covers_truth": covers_truth,
        "assignment_flags": int(tr.sum()),
        "followup_flags": int(follow.sum()),
        "ambiguous": int(ambiguous.sum()),
        "gap": "assignment" if assignment_gap else "followup" if followup_gap else None,
        "unsupported": int(missing.sum()),
        "correct_cause_tp": int((missing & relevant).sum()),
        "wrong_cause_only": int((missing & warn & ~relevant).sum()),
        "tp": int((missing & warn).sum()),
        "fn": int((missing & ~warn).sum()),
        "fp": int((~missing & warn).sum()),
        "tn": int((~missing & ~warn).sum()),
        "ambiguous_tp": int((missing & ambiguous).sum()),
        "ambiguous_fp": int((~missing & ambiguous).sum()),
        **_components(p),
        **_oof(p, t),
        **(_drift(s, p, t) if ident else {}),
    }
    if held:
        return row
    alpha = e.get("selected_alpha")
    require(
        type(alpha) in (int, float) and np.isfinite(alpha) and alpha >= 0,
        "Invalid released gate coefficient",
    )
    alpha = float(alpha)
    drift = p.ate - t.ate_pop
    pehe = _rmse(p.cate - t.cate_q)
    flat = _rmse(p.ate - t.cate_q)
    centered = _centered(p.cate)
    pred_sd = float(np.sqrt(np.mean(centered**2)))
    variable = min(row["true_sd"], pred_sd) > EPS
    arms = _rmse([p.mu0 - t.mu0_q, p.mu1 - t.mu1_q])
    row.update(
        ate=p.ate,
        ate_error=drift,
        ate_se=p.ate_se,
        se_eif=e.get("se_eif_raw"),
        se_fold=e.get("se_fold_raw"),
        se_floor=e.get("se_boundary_floor_raw"),
        se_fixed_target=e.get("se_fixed_target"),
        target_factor0=e.get("target_factor0"),
        target_factor1=e.get("target_factor1"),
        mass_error0=e.get("riesz_balance_residual_arm0"),
        mass_error1=e.get("riesz_balance_residual_arm1"),
        effective_arm0=e.get("riesz_ess_arm0"),
        effective_arm1=e.get("riesz_ess_arm1"),
        target_boundary=e.get("tmle_boundary_hit"),
        target_unattainable=e.get("tmle_boundary_infeasible"),
        target_score=e.get("tmle_score_residual"),
        sparse_outcome=e.get("sparse_outcome_warning"),
        zero_influence=e.get("zero_influence_warning"),
        low=p.ate_ci_low,
        high=p.ate_ci_high,
        interval_width=p.ate_ci_high - p.ate_ci_low,
        hit=bool(p.ate_ci_low <= t.ate_pop <= p.ate_ci_high),
        zero_in_interval=bool(p.ate_ci_low <= 0 <= p.ate_ci_high),
        abs_ate=abs(drift),
        scaled_abs_ate=abs(drift) / scale,
        scaled_signed=drift / scale,
        scaled_width=(p.ate_ci_high - p.ate_ci_low) / scale,
        query_mean_error=float(np.mean(p.cate) - t.ate_query),
        alpha=alpha,
        gate_open=alpha > 0,
        opened=bool(alpha > 0 or pred_sd > EPS),
        nonflat=pred_sd > EPS,
        pred_sd=pred_sd,
        sd_ratio=pred_sd / row["true_sd"] if row["true_sd"] > EPS else None,
        calibration_slope=float(np.mean(centered * centered_truth) / pred_sd**2)
        if variable
        else None,
        pehe=pehe,
        scaled_pehe=pehe / scale,
        centered_pehe=_rmse(_centered(p.cate - t.cate_q)),
        flat_pehe=flat,
        scaled_gain_vs_flat=(flat - pehe) / scale,
        pearson=float(np.corrcoef(centered, centered_truth)[0, 1])
        if variable
        else None,
        spearman=float(spearmanr(p.cate, t.cate_q).statistic) if variable else None,
        arm0_rmse=_rmse(p.mu0 - t.mu0_q),
        arm1_rmse=_rmse(p.mu1 - t.mu1_q),
        arm_rmse=arms,
        scaled_arm_rmse=arms / scale,
        prop_rmse=_rmse(p.propensity_q - t.prop_q)
        if p.propensity_q is not None
        else None,
    )
    return row


def paired(info, s, t, predictions):
    rows = [cell(info, s, t, m, predictions[m]) for m in METHODS]
    a, b = rows
    valid = a["joint_eligible"] and b["joint_eligible"]
    structural = not b["identifiable"]
    pair = {
        "law": b["law"],
        "draw": b["draw"],
        "family": b["family"],
        "group": b["group"],
        "key": b["key"],
        "comparable": valid,
        "null": b["null"],
        "reference_held": a["withheld"],
        "candidate_held": b["withheld"],
    }
    for col in (
        "scaled_abs_ate",
        "scaled_pehe",
        "scaled_arm_rmse",
        "scaled_width",
        "scaled_gain_vs_flat",
        "prop_rmse",
        "abs_ate",
        "pehe",
        "centered_pehe",
    ):
        pair["delta_" + col] = (
            b[col] - a[col]
            if valid and a.get(col) is not None and b.get(col) is not None
            else None
        )
    for col in ("scaled_abs_ate", "scaled_pehe"):
        pair["reference_" + col] = a.get(col) if valid else None
        pair["candidate_" + col] = b.get(col) if valid else None
    mask = _mask(t.metadata["unsupported_q_mask"], s.n_q)
    (ta, fa, _), (tb, fb, _) = [_warnings(predictions[m], s.n_q) for m in METHODS]
    wa, wb = ta | fa, tb | fb
    ca, cb = (fa, fb) if a["gap"] == "followup" else (ta, tb)

    pair.update(
        new_null_open=bool(b["null"] and b.get("opened") and not a.get("opened")),
        new_null_miss=bool(
            b["null"]
            and b.get("zero_in_interval") is False
            and a.get("zero_in_interval") is not False
        ),
        lost_hit=bool(not structural and a.get("hit") and b.get("hit") is False),
        new_suppression=bool(not structural and b["withheld"] and not a["withheld"]),
        new_advisory=bool(not structural and b["advisory"] and not a["advisory"]),
        new_support_release=bool(structural and b["released"] and not a["released"]),
        new_misses=int((mask & wa & ~wb).sum()),
        new_cause_misses=int((mask & ca & ~cb).sum()),
        recovered_cause=int((mask & ~ca & cb).sum()),
        recovered=int((mask & ~wa & wb).sum()),
        new_false_flags=int((~mask & ~wa & wb).sum()),
        cleared_false_flags=int((~mask & wa & ~wb).sum()),
    )
    return rows, pair


def endpoint(pairs, groups, col):
    bylaw = defaultdict(list)
    for row in pairs:
        if row["group"] in groups:
            bylaw[row["law"]].append(row)
    require(bylaw, "Missing endpoint group")
    laws = []
    # Sum original binary floating-point losses exactly. Rounding each
    # difference before averaging can manufacture a win on a permutation.
    sums = {m: Fraction() for m in METHODS}
    paired_total = 0
    for law, entries in sorted(bylaw.items()):
        both = [p for p in entries if p["comparable"]]
        paired_total += len(both)
        d = np.array([p["delta_" + col] for p in both], dtype=float)
        lawrow = {"law": law, "eligible": len(entries), "paired": len(d)}
        exact = {}
        for m in METHODS:
            v = np.array([p[f"{m}_{col}"] for p in both], dtype=float)
            if len(v):
                exact[m] = sum(Fraction(float(x)) for x in v) / len(v)
                sums[m] += exact[m]
            lawrow[m] = float(exact[m]) if len(v) else None
            lawrow[m + "_sd"] = float(v.std(ddof=1)) if len(v) > 1 else None
        lawrow.update(
            delta=float(exact["candidate"] - exact["reference"]) if len(d) else None,
            sd=float(d.std(ddof=1)) if len(d) > 1 else None,
            better=int((d < 0).sum()),
            worse=int((d > 0).sum()),
            equal=int((d == 0).sum()),
        )
        laws.append(lawrow)
    denom = sum(r["eligible"] for r in laws)
    present = [r for r in laws if r["paired"]]
    summary = {
        "metric": col,
        "eligible": denom,
        "paired": paired_total,
        "complete": paired_total == denom,
        "laws": laws,
        "represented_laws": len(present),
    }
    difference = sums["candidate"] - sums["reference"]
    for field, total in {**sums, "delta": difference}.items():
        summary[field] = float(total / len(present)) if present else None
    summary["strictly_lower"] = bool(present and difference < 0)
    # The draws are independent within and across these fixed laws.
    summary["conditional_mcse"] = (
        float(np.sqrt(sum(r["sd"] ** 2 / r["paired"] for r in present)) / len(present))
        if present and all(r["sd"] is not None for r in present)
        else None
    )
    return summary


def _average(rows, field):
    values = [r[field] for r in rows if r.get(field) is not None]
    return float(np.mean(values)) if values else None


def summarize(rows):
    def n(items, field):
        return sum(int(bool(x.get(field))) for x in items)

    def total(field):
        return sum(x[field] for x in rows)

    active = [r for r in rows if r["released"]]
    identified = [r for r in rows if r["identifiable"]]
    usable = [r for r in identified if r["joint_eligible"]]
    nulls = [r for r in active if r["null"]]
    require(all(r["identifiable"] for r in nulls), "Undefined null safety target")
    structural = [r for r in rows if not r["identifiable"]]
    powered = [r for r in usable if r["group"] == "powered"]
    result = {
        "draws": len(rows),
        "released": len(active),
        "advisories": n(rows, "advisory"),
        "withheld": n(rows, "withheld"),
        "identifiable": len(identified),
        "eligible_releases": len(usable),
        "identifiable_releases": n(identified, "released"),
        "all_identifiable_hits": n(identified, "hit"),
        "identifiable_advisories": n(identified, "advisory"),
        "identifiable_nulls": n(identified, "null"),
        "structural_releases": n(structural, "released"),
        "structural_bound_covers_truth": n(structural, "bound_covers_truth"),
        "hits": n(usable, "hit"),
        "false_suppression": n(identified, "withheld"),
        "structural": len(structural),
        "structural_held": n(structural, "withheld"),
        "compatible_hits": n(structural, "contains_range"),
        "nulls": len(nulls),
        "null_advisories": n(nulls, "advisory"),
        "null_hits": n(nulls, "zero_in_interval"),
        "null_opens": n(nulls, "opened"),
        "null_gate_opens": n(nulls, "gate_open"),
        "null_nonflat": n(nulls, "nonflat"),
        "powered": len(powered),
        "powered_nonflat": n(powered, "nonflat"),
        "powered_beats_flat": sum(x["scaled_gain_vs_flat"] > 0 for x in powered),
        "neural_text": n(rows, "neural_text"),
        "numeric_prepared": n(rows, "numeric_prepared"),
        "mean_scaled_signed": _average(usable, "scaled_signed"),
        "scaled_ate_rmse": _rmse([x["scaled_signed"] for x in usable])
        if usable
        else None,
        "mean_scaled_abs_ate": _average(usable, "scaled_abs_ate"),
        "mean_scaled_pehe": _average(usable, "scaled_pehe"),
        "mean_scaled_width": _average(usable, "scaled_width"),
        "mean_scaled_arm_rmse": _average(usable, "scaled_arm_rmse"),
        "mean_prop_rmse": _average(usable, "prop_rmse"),
    }
    for field in (
        "tp",
        "fp",
        "fn",
        "tn",
        "ambiguous_tp",
        "ambiguous_fp",
        "correct_cause_tp",
        "wrong_cause_only",
        "assignment_flags",
        "followup_flags",
    ):
        result[field] = total(field)
    return result


def law_summaries(rows):
    per = defaultdict(list)
    for row in rows:
        per[row["law"], row["method"]].append(row)
    records = []
    for (law, method), group in sorted(per.items()):
        first = group[0]
        result = {
            "law": law,
            "family": first["family"],
            "group": first["group"],
            "method": method,
            "outcome": first["outcome"],
            "scale": first["scale"],
            "truth": first["ate_target"],
            **summarize(group),
        }
        eligible = [row for row in group if row["joint_eligible"]]
        for field in (
            "ate",
            "ate_error",
            "abs_ate",
            "ate_se",
            "interval_width",
            "pehe",
            "centered_pehe",
            "flat_pehe",
            "pred_sd",
            "true_sd",
            "arm_rmse",
            "oof_prop_rmse",
            "oof_arm_rmse",
            "context_mix",
            "pre_plugin",
            "pre_aipw",
            "weight_product",
            "inverse_product",
            "assignment_residual",
            "outcome_residual",
            "targeting_difference",
            "r_loss_drift",
            "r_loss_drift_sd",
            "pearson",
            "spearman",
            "phrase_assignment",
            "sparse_assignment",
            "phrase_arm0",
            "phrase_arm1",
            "sparse_effect",
            "sparse_prior",
            "causal_forest",
            "forest_fallbacks",
            "forest_errors",
            "sd_ratio",
            "calibration_slope",
        ):
            result["mean_" + field] = _average(eligible, field)
        result["rmse_ate"] = (
            _rmse([x["ate_error"] for x in eligible]) if eligible else None
        )
        result["defined_correlations"] = sum(x["pearson"] is not None for x in eligible)
        records.append(result)
    return records


def decision(rows, pairs, public):
    endpoints = {key: endpoint(pairs, *cfg) for key, cfg in ENDPOINTS.items()}
    summary = {m: summarize([r for r in rows if r["method"] == m]) for m in METHODS}
    safety = {
        k: sum(int(r[k]) for r in pairs)
        for k in (
            "new_null_open",
            "new_null_miss",
            "lost_hit",
            "new_suppression",
            "new_advisory",
            "new_support_release",
            "new_misses",
            "new_cause_misses",
            "recovered_cause",
            "recovered",
            "new_false_flags",
            "cleared_false_flags",
        )
    }
    # Eligible comparisons need all draws. The display means for smaller
    # intersections remain descriptive and can never approve a switch.
    gates = {
        key: bool(endpoints[key]["complete"] and endpoints[key]["strictly_lower"])
        for key in ("adjustment", "heterogeneity")
    }
    cand = summary["candidate"]
    gates.update(
        no_new_null_open=safety["new_null_open"] == 0,
        no_new_null_miss=safety["new_null_miss"] == 0,
        no_lost_hit=safety["lost_hit"] == 0,
        no_new_false_suppression=safety["new_suppression"] + safety["new_advisory"]
        == 0,
        no_added_support_misses=safety["new_misses"] + safety["new_support_release"]
        == 0,
        no_lost_correct_cause=safety["new_cause_misses"] == 0,
        no_new_false_flags=safety["new_false_flags"] == 0,
        structural_withholding=cand["structural_held"] == cand["structural"],
        compatible_ranges=cand["compatible_hits"] == cand["structural"],
        public_checks=bool(public["candidate"]["all_passed"]),
    )
    return {
        "endpoints": endpoints,
        "summary": summary,
        "changes": safety,
        "gates": gates,
        "public": public,
        "provisional_switch": all(gates.values()),
        "switch_under_combined_warning_rule": all(
            v
            for k, v in gates.items()
            if k not in ("no_lost_correct_cause", "no_new_false_flags")
        ),
    }


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _validate_pairs(pairs):
    from scripts.swarm.round7_trial import validate_roster

    validate_roster([info for info, _, _, _ in pairs])
    for info, s, t, pp in pairs:
        require(
            fingerprint(dataclasses.asdict(t)) == info["target"]
            and t.study_id == info["study_id"]
            and t.metadata["law_id"] == info["law"]
            and t.metadata["family_id"] == info["family"]
            and t.metadata["evaluation_group"] == info["group"],
            "Truth pairing changed",
        )
        require(
            s.input_digest() == info["key"] and set(pp) == set(METHODS),
            "Missing or mispaired study",
        )


def checked_probes(data):
    """Check completeness as well as the original per-probe decisions."""
    from scripts.swarm.round7_probes import validate_public

    panels = {
        "swap": ("by_outcome", {"binary", "continuous"}),
        "affine": ("components", {"mu0", "mu1", "ate", "cate", "ate_se"}),
        "coding": ("components", {"mu0", "mu1", "ate", "cate"}),
        "batch": ("components", {"mu0", "mu1", "cate"}),
    }
    for record in data["results"]:
        k = record["job"].split(".")[-1]
        if k in panels:
            label, keys = panels[k]
            parts = record["details"][label]
            require(
                set(parts) == keys
                and all(
                    type(v) in (float, int) and np.isfinite(v) and v >= 0
                    for v in parts.values()
                ),
                "Incomplete or invalid public components",
            )
    return validate_public(data)


def render(pairs, folder: Path, *, prediction_commit, freeze, source):
    _validate_pairs(pairs)
    public = ROOT / DOC / "public" / "probes.json"
    data = json.loads(public.read_bytes())
    require(
        canonical(data["settings"]) == canonical(SETTINGS),
        "Different public estimator options",
    )
    checks = checked_probes(data)
    rows = []
    comparisons = []
    for info, s, t, predictions in pairs:
        both, delta = paired(info, s, t, predictions)
        rows.extend(both)
        comparisons.append(delta)
    decision_record = decision(rows, comparisons, checks)
    decision_record.update(
        prediction_commit=prediction_commit,
        frozen_sha256=freeze,
        source_commit=source,
        public_sha256=sha(public),
    )
    folder.mkdir(exist_ok=False)
    write_csv(folder / "cells.csv", rows)
    write_csv(folder / "paired.csv", comparisons)
    write_csv(folder / "laws.csv", law_summaries(rows))
    dump(folder / "summary.json", json.loads(canonical(decision_record)))
