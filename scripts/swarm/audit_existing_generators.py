"""Read-only empirical audit of existing OCI synthetic data generators and shortcuts.

Reproduces key homogeneity, arm-placement, query-dependence, and covariate-only
shortcut measurements on CPU without touching any sealed/heldout oracle roots.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from causal_programs.unified import draw_mechanism, render
from oci.tabular_pfn.prior import PriorConfig
from oci.tabular_pfn.program_prior import load_library, sample_library_study
from oci.tabular_pfn.unified_prior import sample_unified_study

REPO = Path(__file__).resolve().parents[2]


def audit_round01() -> None:
    print("=== 1. ROUND_01.JSON NAMED MACROS & SINGLE-BINARY SLICE ===")
    r1_raw = json.loads((REPO / "benchmarks/prior_rounds/library/round_01.json").read_text())
    macros = r1_raw["grammar"]["macros"]
    named = [m for m in macros if not m["name"].startswith("legacy:")]
    print(f"Named macros count: {len(named)}, total weight: {sum(m['weight'] for m in named):.4f}")
    for m in named:
        p = m["program"]
        t = p["targets"]
        print(
            f"  {m['name']:32s} w={m['weight']:.3f} cols={len(p['columns'])} "
            f"link={p['link']:5s} regime={t['regime']:9s} eff={t['effect_size']} "
            f"tx={t['treat_rate']} y0={t['control_risk']}"
        )

    lib = load_library(REPO / "benchmarks/prior_rounds/library/round_01.json")
    prior = PriorConfig()
    single_bin = 0
    single_bin_named = 0
    single_bin_gaps = []
    n_draws = 1200
    for seed in range(n_draws):
        st = sample_library_study(seed, 256, library=lib, prior=prior)
        X = st["X"]
        if X.shape[1] == 1 and np.all(np.isfinite(X)):
            uniq = np.unique(X[:, 0])
            if len(uniq) == 2 and set(uniq.tolist()) <= {0.0, 1.0}:
                single_bin += 1
                tag = st["meta"].get("tag") or st["meta"].get("macro") or ""
                if "single_binary_confounder" in str(tag):
                    single_bin_named += 1
                ite = st["true_ite"]
                g1 = ite[X[:, 0] == 1].mean()
                g0 = ite[X[:, 0] == 0].mean()
                single_bin_gaps.append(float(g1 - g0))
    print(
        f"In {n_draws} round_01 draws: complete P=1 binary={single_bin}, "
        f"from single_binary_confounder={single_bin_named} "
        f"({100 * single_bin_named / max(1, single_bin):.1f}%)"
    )
    if single_bin_gaps:
        q = np.percentile(single_bin_gaps, [10, 25, 50, 75, 90])
        print(f"  High-minus-low ITE gap percentiles [10,25,50,75,90]: {np.round(q, 4)}")


def audit_unified_v5() -> None:
    print("\n=== 2. UNIFIED_V5.JSON EMPIRICAL AUDIT ===")
    lib = load_library(REPO / "benchmarks/prior_rounds/library/unified_v5.json")
    prior = PriorConfig(
        continuous_outcome_prob=0.25,
        survival_outcome_prob=0.25,
        survival_estimand="rmst",
    )
    n_studies = 600
    counts = {
        "total": 0,
        "binary": 0,
        "continuous": 0,
        "rmst": 0,
        "bin_contracted": 0,
        "bin_contracted_half": 0,
        "unmeasured": 0,
        "extraction": 0,
        "missing_active_any": 0,
        "has_proxy_or_frag_or_sim": 0,
    }
    pure_mod_cov_y0 = []
    pure_mod_cov_y1 = []
    pure_mod_var_diff = []
    shortcut_aucs = []
    shortcut_top1_hits = 0
    shortcut_eval_studies = 0
    shortcut_indep_aucs = []
    shortcut_indep_top1 = 0
    shortcut_indep_n = 0

    for seed in range(1000, 1000 + n_studies):
        st = sample_unified_study(seed, 512, library=lib, prior=prior, n_ctx=384)
        m = st["meta"]
        ot = m["outcome_type"]
        counts["total"] += 1
        counts[ot] += 1
        if ot == "binary":
            mult = m.get("effect_multiplier", 1.0)
            if mult < 0.9999:
                counts["bin_contracted"] += 1
            if mult < 0.5:
                counts["bin_contracted_half"] += 1
        if m.get("unmeasured"):
            counts["unmeasured"] += 1
        if m.get("extraction"):
            counts["extraction"] += 1
        roles = st["roles"]
        active = np.flatnonzero(roles > 0)
        if len(active) and st["M"][:, active].any():
            counts["missing_active_any"] += 1

        # Arm-placement check on continuous pure-modifier studies
        sup = m["support"]
        if (
            len(sup["tau"]) > 0
            and len(set(sup["tau"]) & set(sup["y"])) == 0
            and not m["is_constant_cate"]
        ):
            y0 = st["true_y0"].astype(float)
            y1 = st["true_y1"].astype(float)
            tau = st["true_ite"].astype(float)
            if y0.std() > 1e-6 and tau.std() > 1e-6 and ot == "continuous":
                pure_mod_cov_y0.append(float(np.corrcoef(y0, tau)[0, 1]))
                pure_mod_cov_y1.append(float(np.corrcoef(y1, tau)[0, 1]))
                pure_mod_var_diff.append(float(np.var(y1) - np.var(y0)))

        # Unsupervised covariate-only shortcut check (zero T/Y used!)
        has_extra = any(k in m for k in ("proxy_parents", "fragment", "similarity"))
        if has_extra:
            counts["has_proxy_or_frag_or_sim"] += 1
        if 50 <= st["X"].shape[1] <= 400 and len(active) >= 1 and has_extra:
            X = st["X"].astype(float)
            obs = np.isfinite(X)
            mu = np.where(obs, X, 0.0).sum(0) / np.maximum(1, obs.sum(0))
            Xf = np.where(obs, X, mu)
            sd = Xf.std(0)
            good = sd > 1e-7
            if good.sum() >= 20:
                Z = np.zeros_like(Xf)
                Z[:, good] = (Xf[:, good] - Xf[:, good].mean(0)) / sd[good]
                C = np.abs((Z.T @ Z) / len(Z))
                np.fill_diagonal(C, 0.0)
                max_corr = C.max(axis=1)
                proxy_cols = (
                    {c for c, _ in m.get("proxy_parents", [])}
                    | set(m.get("fragment", []))
                    | set(m.get("similarity", []))
                )
                is_causal_or_proxy = (roles > 0) | np.isin(np.arange(len(roles)), list(proxy_cols))
                is_pure_noise = ~is_causal_or_proxy
                if is_causal_or_proxy.any() and is_pure_noise.any():
                    shortcut_eval_studies += 1
                    top_col = int(np.argmax(max_corr))
                    hit = bool(is_causal_or_proxy[top_col])
                    if hit:
                        shortcut_top1_hits += 1
                    pos = max_corr[is_causal_or_proxy]
                    neg = max_corr[is_pure_noise]
                    auc = float(
                        np.mean(pos[:, None] > neg[None, :])
                        + 0.5 * np.mean(pos[:, None] == neg[None, :])
                    )
                    shortcut_aucs.append(auc)
                    if m.get("column_family", "factor") != "factor":
                        shortcut_indep_n += 1
                        shortcut_indep_aucs.append(auc)
                        if hit:
                            shortcut_indep_top1 += 1

    print("Counts:", counts)
    if pure_mod_cov_y0:
        print(
            f"Continuous pure-modifier arm placement (n={len(pure_mod_cov_y0)}): "
            f"median corr(y0, tau)={np.median(pure_mod_cov_y0):.4f}, "
            f"median corr(y1, tau)={np.median(pure_mod_cov_y1):.4f}, "
            f"frac Var(y1)>Var(y0)={np.mean(np.array(pure_mod_var_diff) > 0):.3f}"
        )
    if shortcut_aucs:
        print(
            f"Covariate-ONLY max-|corr| shortcut on wide unified_v5 (P in [50,400], has proxy/frag/sim, "
            f"n={shortcut_eval_studies}): mean AUROC={np.mean(shortcut_aucs):.4f}, "
            f"top-1 col is causal/proxy={shortcut_top1_hits}/{shortcut_eval_studies} "
            f"({100 * shortcut_top1_hits / shortcut_eval_studies:.1f}%)"
        )
    if shortcut_indep_aucs:
        print(
            f"  Subset column_family=independent_* (n={shortcut_indep_n}): "
            f"mean AUROC={np.mean(shortcut_indep_aucs):.4f}, "
            f"top-1 hit={shortcut_indep_top1}/{shortcut_indep_n} "
            f"({100 * shortcut_indep_top1 / shortcut_indep_n:.1f}%)"
        )

    # Check query-covariate dependence in causal_programs/unified.py
    q_shifts_same = []
    q_shifts_shifted = []
    ctx_y_changed = 0
    n_qtest = 100
    for seed in range(2000, 2000 + n_qtest):
        rng = np.random.default_rng(seed)
        x_ctx = rng.standard_normal((400, 8))
        x_q0 = rng.standard_normal((1, 8))
        x_q_rest_a = rng.standard_normal((127, 8))
        x_q_rest_b = rng.standard_normal((127, 8))
        x_q_rest_shift = rng.standard_normal((127, 8)) + 1.0
        xa = np.vstack([x_ctx, x_q0, x_q_rest_a])
        xb = np.vstack([x_ctx, x_q0, x_q_rest_b])
        xs = np.vstack([x_ctx, x_q0, x_q_rest_shift])
        ma = render(draw_mechanism(lib, seed, xa, n_ctx=400), "binary")
        mb = render(draw_mechanism(lib, seed, xb, n_ctx=400), "binary")
        ms = render(draw_mechanism(lib, seed, xs, n_ctx=400), "binary")
        q_shifts_same.append(abs(float(ma["true_ite"][400] - mb["true_ite"][400])))
        q_shifts_shifted.append(abs(float(ma["true_ite"][400] - ms["true_ite"][400])))
        if not np.array_equal(ma["y"][:400], ms["y"][:400]):
            ctx_y_changed += 1
    print(
        f"Query-covariate leakage (n_ctx=400, n_q=128, {n_qtest} binary studies): "
        f"same-dist mean |delta ite_q0|={100 * np.mean(q_shifts_same):.3f} pp, "
        f"+1SD query shift mean |delta ite_q0|={100 * np.mean(q_shifts_shifted):.3f} pp "
        f"(p95={100 * np.percentile(q_shifts_shifted, 95):.3f} pp), "
        f"studies with changed context labels y_ctx={ctx_y_changed}/{n_qtest}"
    )


def audit_scenarios() -> None:
    print("\n=== 3. BENCHMARKS/SCENARIOS.JSON SIGN & PARAMETER AUDIT ===")
    sc = json.loads((REPO / "benchmarks/scenarios.json").read_text())["scenarios"]
    for s in sc:
        d = s.get("dgp") or {}
        print(
            f"  {s['id']:5s} mat={s['materialization']:22s} "
            f"tx_eff={str(d.get('treatment_effect')):5s} "
            f"mod_str={str(d.get('modifier_strength')):4s} "
            f"tx_rate={str(d.get('target_treatment_rate')):4s} "
            f"y0_rate={str(d.get('target_control_outcome_rate')):4s} "
            f"sizes={s['sizes']}"
        )


if __name__ == "__main__":
    audit_round01()
    audit_unified_v5()
    audit_scenarios()
