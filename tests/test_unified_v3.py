"""Comprehensive Audit-Driven Regression, Statistical & Anti-Cheating Suite for V3.

Covers BOTH ``NestedSmallBaseline`` and ``UnifiedCausalPipelineV3`` across EVERY
Astra audit Appendix regression test and the full swarm verification protocol:

1. Static AST anti-cheating audit (0 violations), ZERO ``benchmarks`` imports in
   ``oci/swarm_pipeline/unified_v3.py``, and ZERO ``np.empty`` calls.
2. §1.1 Exact ``0.0`` outer-fold perturbation invariance (fold-0 label flip AND
   within-arm cyclic shift, ``n=400`` and ``n=160``, BOTH estimators) across
   pre-targeting ``e``, ``mu0``, ``mu1``, every CATE expert incl. ``t_plug_stack``,
   ``delta_oof``, and deployed OOF predictions.
3. §1.2 Complete fold integrity & sparse-support handling:
   - 1-treated-event-in-120 marker test (0 unwritten cells, identical predictions
     under .01 vs .99 markers),
   - 9-treated-in-120 (``causal_forest`` fold-size boundary) AND 11-treated-in-120
     (``x_learner`` arm-size boundary) — zero crashes,
   - 1-treated-in-120 explicit abstention, single-arm rejection (``ValueError``),
     and fractional ``event_indicator_ctx`` rejection (``ValueError``).
4. §2.1 Boundary-aware rare-event variance, separate raw SE vs ``t_crit``, and
   exact TMLE convergence/boundary check:
   - 0-events-in-200 covers true RD ``0.004`` (``p0=0.001, p1=0.005``) with
     ``sparse_outcome_warning=True``,
   - Extreme-init TMLE (``0.5`` vs ``0.99`` with all-zero ``Y``) solves over
     ``[-20, 20]`` (``|ate| < 1e-5``, logs ``tmle_score_residual`` and
     ``tmle_boundary_hit=True``).
5. §2.1 Independent negative controls: randomized, main-effect, and Astra's
   3-way sign interaction (``S = sign(X0)*sign(X1)*sign(X2)``, ``n=500, p=12``)
   with linear & nonlinear weighted balance diagnostics.
6. §2.2 Production unclipped continuous-time-consistent RMST:
   - Heavy-censoring exact ``0.815`` (zero ``[-3, 4]`` clip bias),
   - Within-bin exact ``0.5255`` via jump-time grid + empirical within-bin loc,
   - Exact discrete double robustness (``< 1e-13``) & end-to-end non-PH crossing RMST.
7. §2.4 Exact Joint Box + Moment Coherence Projection on Astra's
   ``[1.4, -0.1, -0.1, -0.1, -0.1]`` counterexample (``0.4, 0.6, 0.2``, exact
   pointwise ``mu1 - mu0 == cate``) + 200-row random check.
8. §2.5 Exact Joint Block-Ridge LOO on Astra's ``n=60, p0=28, p1=3`` correlated
   blocks (``< 1e-12`` vs brute-force LOO refit, primal & dual paths).
9. §2.3 & §3 Separate zero-effect, constant-RD, and constant-OR binary controls,
   plus arm-asymmetric skewed continuous null (``[-1, +9]`` vs symmetric).
10. §4.4 Explicit neural embedder provenance & zero silent fallbacks.
11. All 5 mandatory + 3 extended anti-cheating invariance probes + Gate 5 Do-No-Harm.
"""
from __future__ import annotations

import ast
from dataclasses import replace
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from scipy.special import expit
from scipy.stats import spearmanr

from benchmarks.swarm_bench_v1.anti_cheating import (
    audit_estimator_source,
    probe_column_permutation_and_coding,
    probe_confounded_null_and_prognostic_pair,
    probe_continuous_affine_equivariance,
    probe_high_dim_noise_do_no_harm,
    probe_query_batch_independence,
    probe_rmst_swap_and_horizon_equivariance,
    probe_small_n_stability,
    probe_text_note_order_and_boilerplate_invariance,
    probe_treatment_swap_equivariance,
)
from oci.swarm_pipeline.schema import FactualStudy, PatientHistory, PatientNote
import oci.swarm_pipeline.unified_v3 as u3
from oci.swarm_pipeline.unified_v3 import (
    NestedSmallBaseline,
    UnifiedCausalPipelineV3,
    compute_rmst_pseudo_outcome,
    eval_exact_joint_block_ridge_loo,
    project_joint_box_and_moments,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
UNIFIED_V3_PATH = REPO_ROOT / "oci" / "swarm_pipeline" / "unified_v3.py"


def _astra_binary(n: int) -> FactualStudy:
    """Exact Astra Appendix binary generator."""
    r = np.random.default_rng(71)
    x = r.normal(size=(n, 5))
    a = (r.random(n) < expit(0.6 * x[:, 0])).astype("int8")
    y = (r.random(n) < expit(0.6 * x[:, 0] - 0.5 * x[:, 1] + 0.4 * a * x[:, 2])).astype(float)
    return FactualStudy("audit", "binary", "tabular_only", a, y, 16, x, r.normal(size=(16, 5)))


def _capture_fold0_predictions(est: object, study: FactualStudy) -> tuple[u3._OuterFoldResult, object]:
    captured: dict[str, u3._OuterFoldResult] = {}
    orig = u3._fit_outer_fold_universe

    def _wrap(*args: object, **kwargs: object) -> u3._OuterFoldResult:
        res = orig(*args, **kwargs)  # type: ignore[arg-type]
        if kwargs.get("fold_k") == 0:
            captured["fk0"] = res
        return res

    with patch.object(u3, "_fit_outer_fold_universe", side_effect=_wrap):
        pred = est.fit_predict(study, seed=0)  # type: ignore[attr-defined]
    return captured["fk0"], pred


# ---------------------------------------------------------------------------
# 1. Static AST Audit: Zero Violations, Zero `benchmarks` Imports, Zero `np.empty`
# ---------------------------------------------------------------------------


def test_static_ast_zero_benchmarks_and_zero_np_empty() -> None:
    """unified_v3.py must pass anti-cheating AST audit with ZERO benchmarks imports and ZERO np.empty."""
    rep = audit_estimator_source([UNIFIED_V3_PATH])
    assert rep.passed, f"AST violations: {rep.violations}"

    src = UNIFIED_V3_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(UNIFIED_V3_PATH))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "benchmarks" not in alias.name, f"Forbidden benchmarks import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert "benchmarks" not in mod, f"Forbidden benchmarks import-from: {mod}"
        elif isinstance(node, ast.Attribute):
            if node.attr == "empty" and isinstance(node.value, ast.Name) and node.value.id in ("np", "numpy"):
                pytest.fail(f"Forbidden np.empty call at line {node.lineno}")


# ---------------------------------------------------------------------------
# 2. §1.1 Exact 0.0 Outer-Fold Perturbation Invariance (Flip & Cyclic Shift)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls", [NestedSmallBaseline, UnifiedCausalPipelineV3])
@pytest.mark.parametrize("n", [400, 160])
def test_exact_zero_outer_fold_perturbation_invariance(cls: type, n: int) -> None:
    """Flipping OR within-arm cyclically shifting fold-0 outcomes produces EXACT 0.0 change in ALL
    held-out pre-targeting predictions (e, mu0, mu1, every CATE expert incl. t_plug_stack, delta, deployed)."""
    s = _astra_binary(n)
    n_min = min(int(np.sum(s.A_ctx == 0)), int(np.sum(s.A_ctx == 1)))
    K = 5 if n_min >= 20 else (3 if n_min >= 10 else 2)
    held = u3._swap_symmetric_folds(s.A_ctx, K, 17) == 0

    y_flip = s.Y_ctx.copy()
    y_flip[held] = 1.0 - y_flip[held]

    y_cyc = s.Y_ctx.copy()
    for arm in (0, 1):
        idx = np.where(held & (s.A_ctx == arm))[0]
        if len(idx) > 1:
            y_cyc[idx] = np.roll(y_cyc[idx], 1)

    est = cls(use_neural_text=False)
    fk_orig, _ = _capture_fold0_predictions(est, s)
    fk_flip, _ = _capture_fold0_predictions(est, replace(s, Y_ctx=y_flip))
    fk_cyc, _ = _capture_fold0_predictions(est, replace(s, Y_ctx=y_cyc))

    if cls is UnifiedCausalPipelineV3:
        assert "t_plug_stack" in fk_orig.cate_experts_va

    for pert_name, fk_pert in (("flip", fk_flip), ("cyclic_shift", fk_cyc)):
        assert float(np.max(np.abs(fk_orig.e_va - fk_pert.e_va))) == 0.0, f"{pert_name} leaked e_va"
        assert float(np.max(np.abs(fk_orig.mu0_va - fk_pert.mu0_va))) == 0.0, f"{pert_name} leaked mu0_va"
        assert float(np.max(np.abs(fk_orig.mu1_va - fk_pert.mu1_va))) == 0.0, f"{pert_name} leaked mu1_va"
        assert float(np.max(np.abs(fk_orig.delta_va - fk_pert.delta_va))) == 0.0, f"{pert_name} leaked delta_va"
        for exp_nm in sorted(fk_orig.cate_experts_va):
            d_exp = float(np.max(np.abs(fk_orig.cate_experts_va[exp_nm] - fk_pert.cate_experts_va[exp_nm])))
            assert d_exp == 0.0, f"{pert_name} leaked CATE expert {exp_nm}: {d_exp}"
        for alpha in fk_orig.deployed_va:
            d0 = float(np.max(np.abs(fk_orig.deployed_va[alpha][0] - fk_pert.deployed_va[alpha][0])))
            d1 = float(np.max(np.abs(fk_orig.deployed_va[alpha][1] - fk_pert.deployed_va[alpha][1])))
            assert d0 == 0.0 and d1 == 0.0, f"{pert_name} leaked deployed_va[{alpha}]: {d0}, {d1}"


# ---------------------------------------------------------------------------
# 3. §1.2 Complete Fold Integrity, Marker Test, 9- & 11-Treated, & Input Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls", [NestedSmallBaseline, UnifiedCausalPipelineV3])
def test_sparse_event_marker_9_and_11_treated_and_input_validation(cls: type) -> None:
    """1-treated-event-in-120 has 0 unwritten cells; 9-treated & 11-treated pass cleanly;
    1-treated abstains cleanly; single-arm and fractional event indicators raise ValueError."""
    est = cls(use_neural_text=False)
    s120 = _astra_binary(120)

    # (a) Astra 1-treated-event-in-120 marker test
    y1 = s120.Y_ctx.copy()
    y1[s120.A_ctx == 1] = 0.0
    y1[int(np.argmax(s120.A_ctx))] = 1.0
    s_1ev = replace(s120, Y_ctx=y1)

    orig_empty = np.empty
    preds_marked = []
    for marker in (0.01, 0.99):
        def _marked_empty(shape: object, *args: object, _m: float = marker, **kwargs: object) -> np.ndarray:
            arr = orig_empty(shape, *args, **kwargs)  # type: ignore[arg-type]
            if arr.dtype.kind == "f":
                arr.fill(_m)
            return arr

        with patch.object(np, "empty", _marked_empty):
            p = est.fit_predict(s_1ev, seed=0)
            p.validate(s_1ev.n_q, "binary")
            preds_marked.append(p)
    assert abs(preds_marked[0].ate - preds_marked[1].ate) == 0.0
    assert float(np.max(np.abs(preds_marked[0].mu1 - preds_marked[1].mu1))) == 0.0
    assert float(np.max(np.abs(preds_marked[0].mu0 - preds_marked[1].mu0))) == 0.0
    assert len(preds_marked[0].extra["fallbacks"]) >= 1

    # (b) Astra 9-treated-in-120 (causal_forest n_tr>=60 boundary) AND 11-treated-in-120 (x_learner >=8 boundary)
    for n_tr_arm in (9, 11):
        a_sp = (np.arange(120) < n_tr_arm).astype("int8")
        y_sp = (np.arange(120) % 2).astype(float)
        s_sp = replace(s120, A_ctx=a_sp, Y_ctx=y_sp)
        p_sp = est.fit_predict(s_sp, seed=0)
        p_sp.validate(s_sp.n_q, "binary")
        assert float(np.max(np.abs((p_sp.mu1 - p_sp.mu0) - p_sp.cate))) < 1e-12

    # (c) 1-treated-in-120 -> explicit abstention without crash
    a_one = (np.arange(120) == 0).astype("int8")
    p_abs = est.fit_predict(replace(s120, A_ctx=a_one), seed=0)
    p_abs.validate(s120.n_q, "binary")
    assert p_abs.extra["abstained"] is True
    assert p_abs.extra["abstention_reason"] == "min_arm_lt_2"

    # (d) Single-arm study -> clean ValueError
    s_single = replace(s120, A_ctx=np.zeros(120, dtype="int8"))
    with pytest.raises(ValueError):
        est.fit_predict(s_single, seed=0)

    # (e) Fractional RMST event_indicator_ctx -> clean ValueError before int8 cast
    with pytest.raises(ValueError):
        FactualStudy(
            "bad_rmst", "rmst", "tabular_only",
            s120.A_ctx, np.ones(120), 16, s120.X_manual_ctx, s120.X_manual_q,
            event_time_ctx=np.ones(120),
            event_indicator_ctx=np.full(120, 0.5),
            rmst_horizon=10.0,
        )


# ---------------------------------------------------------------------------
# 4. §2.1 Rare-Event 0/200 Boundary-Aware CI, Separate Raw SE/t_crit, & TMLE Check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls", [NestedSmallBaseline, UnifiedCausalPipelineV3])
def test_zero_events_boundary_aware_ci_and_separate_raw_se(cls: type) -> None:
    """0 events in 200 (100/arm): boundary-aware CI covers true RD 0.004 (p0=0.001, p1=0.005);
    ate_se is true raw SE and ate_ci = ate +- t_crit * ate_se."""
    s = _astra_binary(200)
    s0 = replace(s, A_ctx=np.tile([0, 1], 100).astype("int8"), Y_ctx=np.zeros(200))
    p = cls(use_neural_text=False).fit_predict(s0, seed=0)
    p.validate(s0.n_q, "binary")

    assert p.extra["sparse_outcome_warning"] is True
    assert p.ate_se >= 0.009, f"Expected boundary-aware raw SE >= 0.009, got {p.ate_se}"
    assert p.ate_ci_low <= 0.004 <= p.ate_ci_high, f"CI [{p.ate_ci_low}, {p.ate_ci_high}] missed 0.004"
    half = p.extra["t_crit"] * p.ate_se
    assert p.ate_ci_low == pytest.approx(p.ate - half, rel=1e-9, abs=1e-12)
    assert p.ate_ci_high == pytest.approx(p.ate + half, rel=1e-9, abs=1e-12)


def test_tmle_extreme_init_exactness_and_boundary_logging() -> None:
    """Astra TMLE extreme-init test: Y=0, e=0.5, mu0=0.5, mu1=0.99 solves over [-20, 20]
    (eliminating V2's 0.03181 bias) and logs exact tmle_score_residual & tmle_boundary_hit."""
    A = np.tile([0.0, 1.0], 100)
    Y = np.zeros(200)
    res = u3._honest_tmle_ate_and_ci(
        A, Y, np.full(200, 0.5), np.full(200, 0.5), np.full(200, 0.99),
        np.arange(200) % 5, outcome_type="binary", eta_clip=0.01,
    )
    assert abs(res["ate"]) < 1e-5, f"TMLE failed to converge from extreme init: ate={res['ate']}"
    assert res["tmle_score_residual"] < 1e-5
    assert res["tmle_boundary_hit"] is True
    assert res["sparse_outcome_warning"] is True
    assert res["ci_low"] <= 0.004 <= res["ci_high"]


# ---------------------------------------------------------------------------
# 5. §2.1 Astra's 3-Way Sign Interaction + Randomized & Main-Effect Controls
# ---------------------------------------------------------------------------


def test_astra_negative_controls_and_nonlinear_balance_diagnostics() -> None:
    """Verify randomized, main-effect, and 3-way sign interaction negative controls +
    linear/nonlinear weighted SMD diagnostics on NestedSmallBaseline & UnifiedCausalPipelineV3."""
    n_draws = 10
    results: dict[str, dict[str, list[float]]] = {}

    for cls in (NestedSmallBaseline, UnifiedCausalPipelineV3):
        est = cls(use_neural_text=False)
        results[cls.name] = {}
        for design in ("randomized", "main", "interaction"):
            ates, covs, nl_smds, lin_smds = [], [], [], []
            for i in range(n_draws):
                r = np.random.default_rng(20261219 + i)
                X = r.normal(size=(500, 12))
                Q = r.normal(size=(200, 12))
                S = np.sign(X[:, 0]) if design == "main" else np.prod(np.sign(X[:, :3]), axis=1)
                e = 0.5 + (0.0 if design == "randomized" else 0.25) * S
                A = (r.random(500) < e).astype("int8")
                Y = S + r.normal(size=500)
                st = FactualStudy("audit", "continuous", "tabular_only", A, Y, 200, X, Q)
                pr = est.fit_predict(st, seed=0)
                ates.append(pr.ate)
                covs.append(float(pr.ate_ci_low <= 0.0 <= pr.ate_ci_high))
                lin_smds.append(float(pr.extra["max_std_mean_diff_linear"]))
                nl_smds.append(float(pr.extra["max_std_mean_diff_nonlinear"]))
            results[cls.name][design] = [
                float(np.mean(ates)),
                float(np.mean(covs)),
                float(np.mean(lin_smds)),
                float(np.mean(nl_smds)),
            ]

    # Randomized and main-effect controls must be unbiased & well-covered for BOTH estimators
    for m_name in ("nested_small_baseline", "unified_causal_pipeline_v3"):
        assert abs(results[m_name]["randomized"][0]) < 0.12
        assert results[m_name]["randomized"][1] >= 0.80
        assert abs(results[m_name]["main"][0]) < 0.15
        assert results[m_name]["main"][1] >= 0.70

    # V3's general order-3 interaction capacity substantially reduces 3-way confounding bias
    # without any sign-specific hardcoding, while baseline's nonlinear SMD honestly flags imbalance.
    v3_int_ate, v3_int_cov, _, v3_int_nl_smd = results["unified_causal_pipeline_v3"]["interaction"]
    base_int_ate, base_int_cov, _, base_int_nl_smd = results["nested_small_baseline"]["interaction"]
    base_rct_nl_smd = results["nested_small_baseline"]["randomized"][3]
    print(
        f"\n[Astra 10-draw controls] "
        f"base(rct={results['nested_small_baseline']['randomized'][0]:+.3f} cov={results['nested_small_baseline']['randomized'][1]:.1f}, "
        f"main={results['nested_small_baseline']['main'][0]:+.3f} cov={results['nested_small_baseline']['main'][1]:.1f}, "
        f"3way={base_int_ate:+.3f} cov={base_int_cov:.1f} nl_smd={base_int_nl_smd:.3f}) | "
        f"v3(rct={results['unified_causal_pipeline_v3']['randomized'][0]:+.3f} cov={results['unified_causal_pipeline_v3']['randomized'][1]:.1f}, "
        f"main={results['unified_causal_pipeline_v3']['main'][0]:+.3f} cov={results['unified_causal_pipeline_v3']['main'][1]:.1f}, "
        f"3way={v3_int_ate:+.3f} cov={v3_int_cov:.1f} nl_smd={v3_int_nl_smd:.3f})"
    )
    assert abs(v3_int_ate) < abs(base_int_ate) - 0.30, (
        f"Expected V3 to substantially reduce 3-way confounding bias: v3={v3_int_ate:.3f} vs base={base_int_ate:.3f}"
    )
    assert v3_int_nl_smd < base_int_nl_smd, (
        f"Expected V3 to reduce nonlinear weighted SMD: v3={v3_int_nl_smd:.3f} vs base={base_int_nl_smd:.3f}"
    )
    assert base_int_nl_smd > max(0.35, base_rct_nl_smd + 0.15), (
        f"Expected baseline nl_smd to flag unadjusted 3-way confounding: {base_int_nl_smd:.3f} vs rct={base_rct_nl_smd:.3f}"
    )


# ---------------------------------------------------------------------------
# 6. §2.2 Production Unclipped Continuous-Time-Consistent RMST Exactness
# ---------------------------------------------------------------------------


def test_production_rmst_heavy_censoring_within_bin_and_double_robustness() -> None:
    """Actual production RMST helper passes Astra's heavy-censoring (0.815), within-bin (0.5255),
    exact discrete double robustness (<1e-13), and end-to-end non-PH crossing survival curves."""
    # (a) Astra heavy-censoring counterexample: exact 0.815 without [-3, 4] clip!
    edges20 = np.linspace(0.0, 1.0, 21)
    h1 = np.zeros((3, 20), dtype=np.float64)
    h1[:, 1] = 0.2
    lc1 = np.zeros((3, 20), dtype=np.float64)
    lc1[:, 0] = 0.9
    _, yrr1, fl1 = compute_rmst_pseudo_outcome(
        np.array([0.025, 0.075, 1.0]), np.array([0, 1, 0], dtype=np.int8),
        edges20, h1, lc1, eta_g=0.03, use_continuous_l=True,
    )
    assert abs(float(np.dot([0.90, 0.02, 0.08], yrr1)) - 0.815) < 1e-12
    assert float(np.min(yrr1)) < -6.0  # confirms unclipped -6.585 is preserved!
    assert fl1 == 0.0

    # (b) Astra within-bin counterexample: exact 0.5255 via production grid + within-bin locs!
    t_wb = np.array([0.025, 0.051, 1.0])
    ev_wb = np.array([0, 1, 0], dtype=np.int8)
    edges_wb, locs_wb = u3._build_fold_rmst_grid_and_locs(t_wb, ev_wb, max_bins=32)
    M_wb = len(edges_wb) - 1
    h_wb = np.zeros((3, M_wb), dtype=np.float64)
    j_ev_bin = int(np.searchsorted(edges_wb, 0.051, side="left")) - 1
    h_wb[:, j_ev_bin] = 0.5
    lc_wb = np.zeros((3, M_wb), dtype=np.float64)
    _, yrr2, _ = compute_rmst_pseudo_outcome(
        t_wb, ev_wb, edges_wb, h_wb, lc_wb, bin_locs=locs_wb, eta_g=0.03, use_continuous_l=True,
    )
    assert abs(float(np.dot([0.50, 0.25, 0.25], yrr2)) - 0.5255) < 1e-12

    # (c) Exact discrete double robustness (<1e-13) when either S or G is wrong
    M = 10
    edges = np.linspace(0.0, 1.0, M + 1)
    L_vals = np.array([0.5 * (edges[j - 1] + edges[j]) for j in range(1, M + 1)] + [1.0])
    h_true = np.array([0.04, 0.08, 0.12, 0.10, 0.07, 0.05, 0.05, 0.04, 0.04, 0.03])
    lc_true = np.array([0.03, 0.04, 0.05, 0.06, 0.07, 0.07, 0.06, 0.05, 0.05, 0.04])
    S_t = np.concatenate([[1.0], np.cumprod(1.0 - h_true)])
    G_t = np.concatenate([[1.0], np.cumprod(1.0 - lc_true)])
    p_T = np.array([S_t[j - 1] * h_true[j - 1] for j in range(1, M + 1)] + [S_t[M]])
    p_C = np.array([G_t[j - 1] * lc_true[j - 1] for j in range(1, M + 1)] + [G_t[M]])
    mu_true = float(p_T @ L_vals)

    t_list, ev_list, prob_list = [], [], []
    for T in range(1, M + 2):
        for C in range(1, M + 2):
            prob_list.append(p_T[T - 1] * p_C[C - 1])
            if C >= T:
                t_list.append(L_vals[T - 1] if T <= M else 1.2)
                ev_list.append(1 if T <= M else 0)
            else:
                t_list.append(L_vals[C - 1])
                ev_list.append(0)
    t_arr, ev_arr, probs = np.asarray(t_list), np.asarray(ev_list, dtype=np.int8), np.asarray(prob_list)
    n_pairs = len(t_arr)
    h_t_m, lc_t_m = np.broadcast_to(h_true[None, :], (n_pairs, M)), np.broadcast_to(lc_true[None, :], (n_pairs, M))
    h_w, lc_w = np.full((n_pairs, M), 0.14), np.full((n_pairs, M), 0.09)

    for hm, lcm in ((h_t_m, lc_t_m), (h_w, lc_t_m), (h_t_m, lc_w)):
        _, y_dr, _ = compute_rmst_pseudo_outcome(t_arr, ev_arr, edges, hm, lcm, eta_g=1e-6, use_continuous_l=False)
        assert abs(float(probs @ y_dr) - mu_true) < 1e-13

    # (d) End-to-end non-PH crossing Weibull RMST study for BOTH estimators
    rng = np.random.default_rng(77)
    n_ctx, n_q, H = 360, 80, 365.0
    X_ctx, X_q = rng.standard_normal((n_ctx, 6)), rng.standard_normal((n_q, 6))
    A_ctx = (rng.random(n_ctx) < expit(0.6 * X_ctx[:, 0])).astype(np.int8)
    T0 = 260.0 * np.exp(-0.4 * X_ctx[:, 0] + 0.3 * X_ctx[:, 1]) * rng.weibull(1.6, size=n_ctx)
    T1 = 300.0 * np.exp(-0.4 * X_ctx[:, 0] + 0.5 * X_ctx[:, 2]) * rng.weibull(0.75, size=n_ctx)
    T_true = np.where(A_ctx == 1, T1, T0)
    C_time = rng.exponential(520.0 * np.exp(-0.3 * X_ctx[:, 0]), size=n_ctx)
    t_obs, ev_obs = np.minimum(T_true, C_time), (T_true <= C_time).astype(np.int8)
    st_rmst = FactualStudy(
        "rmst_nonph", "rmst", "tabular_only", A_ctx, t_obs, n_q, X_ctx, X_q,
        event_time_ctx=t_obs, event_indicator_ctx=ev_obs, rmst_horizon=H,
    )
    for cls in (NestedSmallBaseline, UnifiedCausalPipelineV3):
        pr = cls(use_neural_text=False).fit_predict(st_rmst, seed=0)
        pr.validate(n_q, "rmst", horizon=H)
        assert float(np.max(np.abs((pr.mu1 - pr.mu0) - pr.cate))) < 1e-11
        assert "rmst_g_floor_rate" in pr.extra and 0.0 <= pr.extra["rmst_g_floor_rate"] <= 1.0


# ---------------------------------------------------------------------------
# 7. §2.4 Exact Joint Box + Moment Coherence Projection
# ---------------------------------------------------------------------------


def test_exact_joint_box_and_moment_coherence() -> None:
    """Astra counterexample [1.4, -0.1, -0.1, -0.1, -0.1] + random 200-row bounded test."""
    b = np.full(5, 0.5)
    tau = np.array([1.4, -0.1, -0.1, -0.1, -0.1])
    u0, u1 = b - 0.5 * tau, b + 0.5 * tau
    m0, m1, c = project_joint_box_and_moments(u0, u1, u0, u1, 0.4, 0.6, is_bounded=True)
    assert np.all((m0 >= 0.0) & (m0 <= 1.0))
    assert np.all((m1 >= 0.0) & (m1 <= 1.0))
    assert float(np.mean(m0)) == pytest.approx(0.4, abs=1e-12)
    assert float(np.mean(m1)) == pytest.approx(0.6, abs=1e-12)
    assert float(np.mean(c)) == pytest.approx(0.2, abs=1e-12)
    assert float(np.max(np.abs((m1 - m0) - c))) == 0.0

    # Random 200-row bounded stress test with wild out-of-box raw values
    rng = np.random.default_rng(2026)
    u0_r = rng.normal(0.3, 0.9, size=200)
    u1_r = rng.normal(0.7, 0.9, size=200)
    m0_r, m1_r, c_r = project_joint_box_and_moments(u0_r, u1_r, u0_r, u1_r, 0.27, 0.63, is_bounded=True)
    assert np.all((m0_r >= 0.0) & (m0_r <= 1.0)) and np.all((m1_r >= 0.0) & (m1_r <= 1.0))
    assert float(np.mean(m0_r)) == pytest.approx(0.27, abs=1e-12)
    assert float(np.mean(m1_r)) == pytest.approx(0.63, abs=1e-12)
    assert float(np.mean(c_r)) == pytest.approx(0.36, abs=1e-12)
    assert float(np.max(np.abs((m1_r - m0_r) - c_r))) == 0.0


# ---------------------------------------------------------------------------
# 8. §2.5 Exact Joint Block-Ridge LOO (<1e-12 vs Brute-Force Refit, ALL p_0)
# ---------------------------------------------------------------------------


def test_exact_joint_block_ridge_loo_astra_correlated_blocks() -> None:
    """Astra n=60, p0=28, p1=3 correlated blocks: closed-form joint LOO matches brute-force
    deletion refit to <1e-12 for fixed penalties, auto-selected penalties, and wide p>n dual case."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 28))
    Z = X[:, :3] + rng.normal(size=(60, 3))
    y = 2.0 * X[:, 0] + 2.0 * Z[:, 1] + rng.normal(size=60)
    bf = u3._BlockBundle(
        {"manual": X, "text_svd": Z},
        {"manual": [f"x{i}" for i in range(28)], "text_svd": [f"z{i}" for i in range(3)]},
        ("manual", "text_svd"),
    )

    def _brute_force_loo(bf_in: u3._BlockBundle, y_in: np.ndarray, lams: list[float]) -> float:
        errs = []
        for i in range(bf_in.n_rows):
            tr = np.arange(bf_in.n_rows) != i
            mi = u3._fit_joint_block_ridge(bf_in.slice_rows(tr), y_in[tr], fixed_lambdas=lams)
            pi = mi.predict(bf_in.slice_rows(np.array([i])))[0]
            errs.append((y_in[i] - pi) ** 2)
        return float(np.mean(errs))

    # (a) Fixed Astra penalties (p0=28 > 0.45*60 = 27)
    lams_fixed = [10.0, 29.2401773821]
    mod_fixed = u3._fit_joint_block_ridge(bf, y, fixed_lambdas=lams_fixed)
    assert abs(mod_fixed.loo_mse - _brute_force_loo(bf, y, lams_fixed)) < 1e-12

    # (b) Auto-selected penalties via coordinate LOO descent
    mod_auto = u3._fit_joint_block_ridge(bf, y, allow_null_primary=True)
    assert abs(mod_auto.loo_mse - _brute_force_loo(bf, y, mod_auto.lambdas)) < 1e-12

    # (c) Wide dual path (p_act > n): p0=50, p1=30, n=40
    X_w = rng.normal(size=(40, 50))
    Z_w = X_w[:, :30] + rng.normal(size=(40, 30))
    y_w = 1.5 * X_w[:, 0] + Z_w[:, 1] + rng.normal(size=40)
    bf_w = u3._BlockBundle(
        {"manual": X_w, "text_svd": Z_w},
        {"manual": [f"x{i}" for i in range(50)], "text_svd": [f"z{i}" for i in range(30)]},
        ("manual", "text_svd"),
    )
    mod_w = u3._fit_joint_block_ridge(bf_w, y_w, fixed_lambdas=[15.0, 25.0])
    assert abs(mod_w.loo_mse - _brute_force_loo(bf_w, y_w, [15.0, 25.0])) < 1e-12


# ---------------------------------------------------------------------------
# 9. §2.3 & §3 Separate Zero-Effect, Constant-RD, Constant-OR & Asymmetric-Skew Controls
# ---------------------------------------------------------------------------


def test_separate_binary_controls_and_asymmetric_arm_skew_null() -> None:
    """Verify separate zero-effect, constant-RD, constant-OR binary regimes AND Astra's
    arm-asymmetric [-1, +9] (p=0.9, 0.1) vs symmetric continuous null (zero clip-induced bias)."""
    est = UnifiedCausalPipelineV3(use_neural_text=False)

    # (a) Binary zero-effect null: mu0(X) == mu1(X)
    rng = np.random.default_rng(301)
    X_c, X_q = rng.standard_normal((700, 8)), rng.standard_normal((200, 8))
    A = (rng.random(700) < expit(0.7 * X_c[:, 0] - 0.5 * X_c[:, 1])).astype("int8")
    p0_z = expit(0.8 * X_c[:, 0] - 0.6 * X_c[:, 1])
    Y_z = (rng.random(700) < p0_z).astype(float)
    pr_z = est.fit_predict(FactualStudy("zero_eff", "binary", "tabular_only", A, Y_z, 200, X_c, X_q), seed=0)
    assert abs(pr_z.ate) < 0.08
    assert float(np.std(pr_z.cate)) <= 0.03

    # (b) Binary constant Risk Difference (+0.15 constant across varying baseline risk)
    p0_rd = 0.15 + 0.55 * expit(1.0 * X_c[:, 0] - 0.7 * X_c[:, 1])
    p1_rd = p0_rd + 0.15
    Y_rd = (rng.random(700) < np.where(A == 1, p1_rd, p0_rd)).astype(float)
    pr_rd = est.fit_predict(FactualStudy("const_rd", "binary", "tabular_only", A, Y_rd, 200, X_c, X_q), seed=0)
    assert abs(pr_rd.ate - 0.15) < 0.09
    assert float(np.std(pr_rd.cate)) <= 0.04

    # (c) Binary constant Odds Ratio (+1.4 logit shift across wide baseline risk -> genuine RD heterogeneity!)
    eta0_c = 1.6 * X_c[:, 0] - 1.1 * X_c[:, 1]
    eta0_q = 1.6 * X_q[:, 0] - 1.1 * X_q[:, 1]
    Y_or = (rng.random(700) < np.where(A == 1, expit(eta0_c + 1.4), expit(eta0_c))).astype(float)
    true_rd_q = expit(eta0_q + 1.4) - expit(eta0_q)
    pr_or = est.fit_predict(FactualStudy("const_or", "binary", "tabular_only", A, Y_or, 200, X_c, X_q), seed=0)
    assert abs(pr_or.ate - float(np.mean(true_rd_q))) < 0.09
    assert pr_or.ate_ci_low <= float(np.mean(true_rd_q)) <= pr_or.ate_ci_high

    # (d) Arm-asymmetric skew null: arm 1 has E[eps]=0 with [-1, +9] (p=0.9, 0.1); arm 0 symmetric N(0, 1)
    #     (MAD-clipping in V21 shifted mean to -0.6; unclipped V3 must remain unbiased around 0!)
    ates_sk, sds_sk = [], []
    for s_idx in range(4):
        rs = np.random.default_rng(400 + s_idx)
        Xs, Qs = rs.standard_normal((600, 8)), rs.standard_normal((150, 8))
        As = (rs.random(600) < expit(0.6 * Xs[:, 0])).astype("int8")
        # Covariate-dependent arm-1 skew intensity (tests spurious interaction trap!)
        scale1 = 0.5 + 0.5 * (Xs[:, 2] > 0.0).astype(float)
        eps1 = scale1 * np.where(rs.random(600) < 0.9, -1.0, 9.0)
        eps0 = rs.standard_normal(600)
        Ys = 0.8 * Xs[:, 0] - 0.5 * Xs[:, 1] + np.where(As == 1, eps1, eps0)
        prs = est.fit_predict(FactualStudy("asym_skew", "continuous", "tabular_only", As, Ys, 150, Xs, Qs), seed=0)
        ates_sk.append(prs.ate)
        sds_sk.append(float(np.std(prs.cate)))
    assert abs(float(np.mean(ates_sk))) < 0.35, f"Asymmetric-skew ATE biased: {ates_sk}"
    assert float(np.mean(sds_sk)) < 0.25, f"Asymmetric-skew spurious CATE SD too high: {sds_sk}"


# ---------------------------------------------------------------------------
# 10. §4.4 Explicit Neural Provenance & Zero Silent Fallbacks
# ---------------------------------------------------------------------------


def test_neural_provenance_logging_and_zero_silent_fallbacks() -> None:
    """Every run logs neural provenance fields explicitly with clear fallback reasons."""
    # (a) Tabular-only study -> no_notes_in_study
    s_tab = _astra_binary(120)
    p_tab = UnifiedCausalPipelineV3(use_neural_text=True).fit_predict(s_tab, seed=0)
    assert p_tab.extra["neural_text_active"] is False
    assert p_tab.extra["neural_fallback_reason"] == "no_notes_in_study"
    for k in ("neural_model_path", "neural_weights_sha256", "neural_device_used"):
        assert k in p_tab.extra

    # (b) Notes study with use_neural_text=False -> disabled_by_config
    rng = np.random.default_rng(501)
    Z_c, Z_q = rng.standard_normal((120, 2)), rng.standard_normal((20, 2))
    def _mk_h(Z: np.ndarray) -> tuple[PatientHistory, ...]:
        return tuple(
            PatientHistory(notes=(PatientNote(-30.0, "prog", "severe fatigue" if Z[i, 0] > 0 else "mild symptoms"),))
            for i in range(len(Z))
        )
    A = (rng.random(120) < expit(0.6 * Z_c[:, 0])).astype("int8")
    Y = (rng.random(120) < expit(0.6 * Z_c[:, 0] + 0.4 * A * Z_c[:, 1])).astype(float)
    s_txt = FactualStudy("txt_prov", "binary", "longitudinal_text_only", A, Y, 20, histories_ctx=_mk_h(Z_c), histories_q=_mk_h(Z_q))

    p_dis = UnifiedCausalPipelineV3(use_neural_text=False).fit_predict(s_txt, seed=0)
    assert p_dis.extra["neural_text_active"] is False
    assert p_dis.extra["neural_fallback_reason"] == "disabled_by_config"

    # (c) Active custom callable embedder -> neural_text_active=True, fallback_reason=None
    def _mock_enc(texts: list[str]) -> np.ndarray:
        return np.array([[1.0 if "severe" in t else -1.0, len(t) / 20.0] for t in texts], dtype=np.float64)

    p_act = UnifiedCausalPipelineV3(use_neural_text=True, note_embedder=_mock_enc).fit_predict(s_txt, seed=0)
    assert p_act.extra["neural_text_active"] is True
    assert p_act.extra["neural_fallback_reason"] is None
    assert p_act.extra["neural_model_path"] == "custom_callable"
    assert p_act.extra["neural_device_used"] == "custom_callable"


# ---------------------------------------------------------------------------
# 11. All 5 Mandatory + 3 Extended Anti-Cheating Probes + Gate 5 Do-No-Harm
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls", [NestedSmallBaseline, UnifiedCausalPipelineV3])
def test_mandatory_extended_probes_and_gate5(cls: type) -> None:
    """ALL 5 mandatory + 3 extended anti-cheating invariance probes + Gate 5 Do-No-Harm pass."""
    est = cls(use_neural_text=False)
    for fn in (
        probe_treatment_swap_equivariance,
        probe_continuous_affine_equivariance,
        probe_column_permutation_and_coding,
        probe_query_batch_independence,
        probe_confounded_null_and_prognostic_pair,
        probe_text_note_order_and_boilerplate_invariance,
        probe_small_n_stability,
        probe_rmst_swap_and_horizon_equivariance,
    ):
        res = fn(est, seed=0)
        assert res.passed, f"{cls.__name__} probe {res.name} FAILED: {res.details}"

    dnh = probe_high_dim_noise_do_no_harm(est, seed=0)
    assert dnh.details["ate_err_noisy"] <= 3.5 * dnh.details["eif_se_n"], (
        f"{cls.__name__} Gate5 single-block ATE degraded: {dnh.details}"
    )
    if cls is UnifiedCausalPipelineV3:
        # Single-block 200 pure-noise columns: V3 retains strong CATE & near-oracle ATE
        assert dnh.details["ate_err_noisy"] <= 1.5 * dnh.details["eif_se_n"], (
            f"V3 Gate5 ATE degraded: {dnh.details}"
        )
        assert dnh.details["pehe_noisy"] < 0.42, f"V3 Gate5 single-block noisy PEHE too high: {dnh.details}"


def test_gate5_multiblock_do_no_harm_75pct_retention() -> None:
    """True Gate 5 multi-block Do-No-Harm: adding pure-noise unstructured text notes to a clean
    tabular study retains >= 75% of CATE skill (and keeps ATE error tightly bounded) for BOTH models."""
    rng = np.random.default_rng(6501)
    n_ctx, n_q, p = 500, 200, 8
    X_ctx = rng.standard_normal((n_ctx, p))
    X_q = rng.standard_normal((n_q, p))
    e_ctx = np.clip(expit(0.8 * X_ctx[:, 0] - 0.7 * X_ctx[:, 1]), 0.06, 0.94)
    A_ctx = (rng.random(n_ctx) < e_ctx).astype(np.int8)
    b_ctx = 1.0 * X_ctx[:, 0] - 0.8 * X_ctx[:, 1] + 0.5 * X_ctx[:, 3]
    tau_ctx = 0.2 + 0.75 * X_ctx[:, 2] - 0.55 * X_ctx[:, 4]
    Y_ctx = b_ctx + (A_ctx - 0.5) * tau_ctx + rng.standard_normal(n_ctx)
    tau_q = 0.2 + 0.75 * X_q[:, 2] - 0.55 * X_q[:, 4]

    # Pure noise random vocabulary notes (uncorrelated with X, A, Y)
    vocab = [f"tok{i:03d}" for i in range(120)]
    def _noise_hist(n_rows: int) -> tuple[PatientHistory, ...]:
        out = []
        for _ in range(n_rows):
            w1 = " ".join(rng.choice(vocab, size=10, replace=True))
            w2 = " ".join(rng.choice(vocab, size=10, replace=True))
            out.append(PatientHistory(notes=(PatientNote(-60.0, "intake", w1), PatientNote(-7.0, "prog", w2))))
        return tuple(out)

    s_clean = FactualStudy("g5_clean", "continuous", "tabular_only", A_ctx, Y_ctx, n_q, X_ctx, X_q)
    s_noisy = FactualStudy(
        "g5_noisy_mm", "continuous", "multimodal", A_ctx, Y_ctx, n_q, X_ctx, X_q,
        histories_ctx=_noise_hist(n_ctx), histories_q=_noise_hist(n_q),
    )

    def _skill(pred_c: np.ndarray, true_c: np.ndarray) -> float:
        pc, tc = pred_c - float(np.mean(pred_c)), true_c - float(np.mean(true_c))
        return 1.0 - float(np.mean((pc - tc) ** 2)) / max(float(np.mean(tc * tc)), 1e-12)

    for cls in (NestedSmallBaseline, UnifiedCausalPipelineV3):
        est = cls(use_neural_text=False)
        pc = est.fit_predict(s_clean, seed=0)
        pn = est.fit_predict(s_noisy, seed=0)
        sk_c = _skill(pc.cate, tau_q)
        sk_n = _skill(pn.cate, tau_q)
        assert sk_c > 0.60, f"{cls.__name__} clean skill too low: {sk_c:.3f}"
        assert sk_n >= 0.75 * sk_c, (
            f"{cls.__name__} failed Gate 5 75% retention: clean_skill={sk_c:.3f}, noisy_skill={sk_n:.3f}"
        )
        assert abs(pn.ate - pc.ate) < 0.15, f"{cls.__name__} ATE drifted under pure-noise text block: {pc.ate} -> {pn.ate}"
