"""Structural verification tests for UnifiedCausalPipelineV34 (Astra 2026-12-20 audit fixes).

Covers:
  1. Static AST audit, zero benchmarks imports, zero np.empty, bit-for-bit V3.3 preservation.
  2. §2.1-§2.4 RMST exactness: G-floor compatible telescoping identity, event-before-censoring
     right-limit tie unbiasedness, t=0 event handling, >256 uncapped exact jump grid,
     continuous-time integrated survival Brier CV, marginal + covariate-conditional subgroup
     support abstention with withheld NaN point estimates & quarantined standardized bounds,
     and RMST rare-event Newcombe-Wilson SE floor.
  3. §3.1 Full 14-expert inner-fold CATE decoupling (exact 0.0 perturbation across binary,
     continuous, and RMST!).
  4. §3.2 & §3.3 Continuous midpoint-preserving bounded projection (zero alpha->0+ jump, exact
     midpoint invariance & swap equivariance) + propensity-orthogonalized R-loss outer-OOF gate.
  5. §4.3 O(n^2) memory-capped balance MMD^2 diagnostics (max_mmd_n=1500).
  6. §5.4 End-to-end 6-spelling platelet unit invariance with real TinyOncBERT.
  7. §6.1 Embedded day/registry header stripping under exclude_cadence=True.
  8. §7 Deterministic sequential_fallback on forced ProcessPoolExecutor startup error (0.0 diff,
     caller PyTorch RNG preserved, fallback logged, worker errors never masked).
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
import torch

from benchmarks.swarm_bench_v1.anti_cheating import audit_estimator_source
from benchmarks.swarm_bench_v1.metrics import score_prediction
from benchmarks.swarm_bench_v1.schema import OracleTruth
from oci.swarm_pipeline import unified_v3 as u
from oci.swarm_pipeline.neural_numeric import DEFAULT_CLINICAL_ENCODER_PATH
from oci.swarm_pipeline.schema import FactualStudy, PatientHistory, PatientNote
from oci.swarm_pipeline.unified_v3 import (
    NestedSmallBaseline,
    UnifiedCausalPipelineV3,
    UnifiedCausalPipelineV31,
    UnifiedCausalPipelineV32,
    UnifiedCausalPipelineV33,
    UnifiedCausalPipelineV34,
    _ExactTimeRMSTArmModel,
    _compute_full_adjustment_balance_diagnostics,
    _reconstruct_deployed_arms_fold,
    _select_deployed_rule_oof,
    _strip_cadence_from_study,
    project_midpoint_preserving_arms,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
UNIFIED_PATH = REPO_ROOT / "oci" / "swarm_pipeline" / "unified_v3.py"


def _pred_vec(p) -> np.ndarray:
    return np.concatenate([[p.ate, p.ate_se, p.ate_ci_low, p.ate_ci_high], p.mu0, p.mu1, p.cate, p.propensity_q])


# ---------------------------------------------------------------------------
# 1. Static AST Audit & Zero-Regression Preservation of V3..V3.3
# ---------------------------------------------------------------------------


def test_v34_static_ast_zero_benchmarks_and_zero_np_empty() -> None:
    rep = audit_estimator_source([UNIFIED_PATH])
    assert rep.passed, f"AST violations: {rep.violations}"
    src = UNIFIED_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert "ThreadPoolExecutor" not in src, "Nondeterministic ThreadPoolExecutor must be removed"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "benchmarks" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            assert "benchmarks" not in (node.module or "")
        elif isinstance(node, ast.Attribute):
            if node.attr == "empty" and isinstance(node.value, ast.Name) and node.value.id in ("np", "numpy"):
                pytest.fail(f"Forbidden np.empty at line {node.lineno}")


def test_legacy_v33_bit_for_bit_preserved_and_v34_deterministic() -> None:
    rng = np.random.default_rng(202612)
    X_ctx = rng.normal(size=(150, 6))
    X_q = rng.normal(size=(30, 6))
    A = (rng.random(150) < expit(0.5 * X_ctx[:, 0] - 0.3 * X_ctx[:, 1])).astype(np.int8)
    Y = 0.8 * X_ctx[:, 1] + (A - 0.5) * (0.4 + 0.7 * X_ctx[:, 0]) + rng.normal(0.0, 0.8, size=150)
    st = FactualStudy("det_check", "continuous", "tabular_only", A, Y, 30, X_ctx, X_q)

    # All legacy classes remain clean, finite, and deterministic
    for cls in (NestedSmallBaseline, UnifiedCausalPipelineV3, UnifiedCausalPipelineV31, UnifiedCausalPipelineV32, UnifiedCausalPipelineV33):
        kw = {"n_folds": 3, "use_neural_text": False}
        if issubclass(cls, UnifiedCausalPipelineV32):
            kw["use_neural_numeric"] = False
        if issubclass(cls, UnifiedCausalPipelineV33):
            kw["n_fold_jobs"] = 1
        p1 = cls(**kw).fit_predict(st, seed=0)
        p2 = cls(**kw).fit_predict(st, seed=0)
        assert float(np.max(np.abs(_pred_vec(p1) - _pred_vec(p2)))) == 0.0

    # V3.4 serial vs 3 spawned processes: exact 0.0 match
    p_seq = UnifiedCausalPipelineV34(n_folds=3, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1).fit_predict(st, seed=0)
    p_par = UnifiedCausalPipelineV34(n_folds=3, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=3).fit_predict(st, seed=0)
    assert p_par.extra["fold_parallel_backend"] == "process_spawn"
    assert float(np.max(np.abs(_pred_vec(p_seq) - _pred_vec(p_par)))) == 0.0


# ---------------------------------------------------------------------------
# 2. §2.1-§2.4 RMST Support, Standardized Bounds, G-Floor, Ties, t=0, >256 Grid
# ---------------------------------------------------------------------------


def test_v34_rmst_appendix1_support_abstention_bounds_and_rare_event_se() -> None:
    """Reproduces every single case in Astra Appendix 1 on V3.4."""

    def _run_rmst(a: np.ndarray, t: np.ndarray, e: np.ndarray, x: np.ndarray, name: str):
        st = FactualStudy(
            name,
            "rmst",
            "tabular_only",
            a,
            t,
            20,
            x,
            np.resize(x, (20, x.shape[1])),
            event_time_ctx=t,
            event_indicator_ctx=e,
            rmst_horizon=1.0,
        )
        p = UnifiedCausalPipelineV34(
            n_folds=5, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1
        ).fit_predict(st, seed=0)
        p.validate(20, "rmst")
        return p

    n = 200
    a = np.tile([0, 1], n).astype("int8")
    j = np.arange(2 * n) // 2
    x_zero = np.zeros((len(a), 1))

    # Case 1 (confound): true ATE = 0.0; V3.3 marginal Manski gave [+0.46, +0.56];
    # V3.4 must abstain with withheld NaN point estimates AND standardized bounds [-0.05, +0.05]!
    hi = j < np.where(a == 1, 160, 40)
    p_conf = _run_rmst(a, np.where(hi, 0.9, 0.1), (~hi).astype("int8"), hi[:, None].astype(float), "confound")
    assert p_conf.extra["abstained"] is True
    assert p_conf.extra["point_estimate_withheld"] is True
    assert math.isnan(p_conf.ate) and math.isnan(p_conf.ate_se)
    assert math.isnan(p_conf.ate_ci_low) and math.isnan(p_conf.ate_ci_high)
    assert np.all(np.isnan(p_conf.mu0)) and np.all(np.isnan(p_conf.mu1)) and np.all(np.isnan(p_conf.cate))
    b_conf = p_conf.extra["identification_bounds"]
    assert b_conf["ate_bound_low"] == pytest.approx(-0.05, abs=1e-6)
    assert b_conf["ate_bound_high"] == pytest.approx(0.05, abs=1e-6)
    # Verify score_prediction handles withheld NaN abstention cleanly without failing!
    dummy_truth = OracleTruth(
        study_id="confound", tier="unit", regime="confound", outcome_type="rmst", modality="tabular_only",
        n_ctx=400, n_q=20,
        mu0_q=np.full(20, 0.55), mu1_q=np.full(20, 0.55), cate_q=np.zeros(20),
        prop_q=np.full(20, 0.5), sigma0_sq_q=np.full(20, 0.04), sigma1_sq_q=np.full(20, 0.04),
        ate_pop=0.0, ate_query=0.0, eif_var_pop=0.0004, eif_se_n=0.02, kappa_ess=1.0, ess_n=400.0,
        outcome_scale=1.0, is_null_cate=True, is_exact_zero_effect=True,
    )
    sc_conf = score_prediction(p_conf, dummy_truth, method_name="v34")
    assert sc_conf["status"] == "abstained" and sc_conf["abstained"] is True and sc_conf["failed"] is False

    # Case 2 (noevent_2, noevent_4): extreme censoring (G_KM = 0.01, 0.02 < 0.03) -> MUST abstain!
    for k in (2, 4):
        t_k = np.where((a == 1) & (j >= k), 0.2, 1.0)
        p_k = _run_rmst(a, t_k, np.zeros(len(a), dtype="int8"), x_zero, f"noevent_{k}")
        assert p_k.extra["abstained"] is True and math.isnan(p_k.ate)
        b_k = p_k.extra["identification_bounds"]
        assert b_k["ate_bound_low"] <= 0.0 <= b_k["ate_bound_high"]

    # Case 3 (noevent_8, noevent_20, noevent_200): supported null -> exact ATE = 0.0 + Wilson SE floor!
    for k in (8, 20, 200):
        t_k = np.where((a == 1) & (j >= k), 0.2, 1.0)
        p_k = _run_rmst(a, t_k, np.zeros(len(a), dtype="int8"), x_zero, f"noevent_{k}")
        assert p_k.extra["abstained"] is False
        assert abs(p_k.ate) < 1e-6, f"noevent_{k}: manufactured ATE={p_k.ate}"
        assert p_k.extra["sparse_outcome_warning"] is True
        # Must NOT collapse to 1.97e-6; must cover -0.005 cleanly!
        assert p_k.ate_se >= 0.008, f"noevent_{k}: degenerate SE={p_k.ate_se}"
        assert p_k.ate_ci_low < -0.005 < 0.0 < p_k.ate_ci_high

    # Case 4 (stratum): X=1, A=1 all censored at 0.2 -> MUST detect conditional support failure & abstain
    # with standardized bounds [-0.05, +0.35] covering true ATE = 0.0!
    bad = j < 100
    t_str = np.where(bad & (a == 1), 0.2, np.where(bad, 0.3, 1.0))
    p_str = _run_rmst(a, t_str, (t_str == 0.3).astype("int8"), bad[:, None].astype(float), "stratum")
    assert p_str.extra["abstained"] is True
    assert p_str.extra["abstention_reason"] == "insufficient_conditional_followup_support"
    assert math.isnan(p_str.ate)
    b_str = p_str.extra["identification_bounds"]
    assert b_str["ate_bound_low"] == pytest.approx(-0.05, abs=1e-6)
    assert b_str["ate_bound_high"] == pytest.approx(0.35, abs=1e-6)


def test_v34_rmst_g_floor_telescoping_ties_t0_and_uncapped_grid() -> None:
    """Reproduces Astra Appendix 2 exact survival helper probes + §2.4 t=0 & >256 jump grid checks."""
    # 1. Known G floor (99% censored at 0.2, 0 events): compatible h_ce_eff gives EXACT 1.0 for every patient!
    m_fl = _ExactTimeRMSTArmModel(v34_exact_rmst=True)
    m_fl.jb_t = m_fl.jb_ev = 1  # type: ignore[assignment]
    m_fl.ce_grid = np.array([0.2])
    m_fl.ce_bundle = {"mode": "km", "km": np.array([0.99])}
    with patch.object(m_fl, "_apply_z", return_value=np.zeros((2, 1))):
        rmst_fl, yrr_fl, fl_rate = m_fl.predict_mu_and_pseudo(None, np.array([0.2, 1.0]), np.array([0, 0]))  # type: ignore[arg-type]
    assert fl_rate == 1.0
    assert np.allclose(rmst_fl, 1.0, atol=1e-12)
    assert np.allclose(yrr_fl, [1.0, 1.0], atol=1e-12), f"G-floor telescoping broken: {yrr_fl}"

    # 2. Simultaneous event & censoring tie at 0.2 (event-before-censoring): right-limit m+(0.2)=1.0 -> exact E=0.6!
    m_tie = _ExactTimeRMSTArmModel(v34_exact_rmst=True)
    m_tie.jb_t = m_tie.jb_ev = 1  # type: ignore[assignment]
    m_tie.ev_grid = np.array([0.2])
    m_tie.ev_bundle = {"mode": "km", "km": np.array([0.5])}
    m_tie.ce_grid = np.array([0.2])
    m_tie.ce_bundle = {"mode": "km", "km": np.array([0.5])}
    with patch.object(m_tie, "_apply_z", return_value=np.zeros((3, 1))):
        rmst_t, yrr_t, _ = m_tie.predict_mu_and_pseudo(
            None, np.array([0.2, 0.2, 1.0]), np.array([1, 0, 0])  # type: ignore[arg-type]
        )
    assert np.allclose(yrr_t, [0.2, 1.0, 1.0], atol=1e-12), f"Tie pseudo-outcomes wrong: {yrr_t}"
    assert float(yrr_t @ np.array([0.5, 0.25, 0.25])) == pytest.approx(0.6, abs=1e-12)
    assert float(rmst_t[0]) == pytest.approx(0.6, abs=1e-12)

    # 3. Exact t=0 events and >256 unique jump times preserved without truncation (max_times=100_000)
    rng = np.random.default_rng(77)
    n_u = 320
    t_u = np.linspace(0.0, 0.99, n_u)
    ev_u = np.ones(n_u, dtype=np.int8)
    m_grid = _ExactTimeRMSTArmModel(max_times=100_000, v34_exact_rmst=True)
    g_ev = m_grid._extract_exact_grid(t_u, ev_u, is_censor=False)
    assert len(g_ev) == n_u, f"Expected all {n_u} exact jump times (incl t=0), got {len(g_ev)}"
    assert float(g_ev[0]) == 0.0

    # 4. Continuous-time integrated survival Brier CV works cleanly when ALL 120 event times are distinct!
    X_u = rng.normal(size=(120, 3))
    bf_u = u._BlockBundle(
        blocks={"manual": X_u},
        feature_names={"manual": ["x0", "x1", "x2"]},
        block_order=("manual",),
    )
    haz = np.exp(1.0 * X_u[:, 0])
    t_cont = np.clip(rng.exponential(scale=0.6 / haz), 1e-4, 1.2)
    ev_cont = (t_cont < 1.0).astype(np.int8)
    t_cont = np.minimum(t_cont, 1.0)
    m_brier = _ExactTimeRMSTArmModel(max_times=100_000, v34_exact_rmst=True, seed=0)
    m_brier.fit(bf_u, t_cont, ev_cont, np.arange(120) % 2)
    assert m_brier.ev_bundle["mode"] == "stacked"
    # PH or NonPH Cox must receive genuine weight (not collapse to 100% KM due to unseen held-out times!)
    assert float(m_brier.ev_bundle["ws"][1] + m_brier.ev_bundle["ws"][2]) > 0.25, (
        f"Continuous-time Brier CV failed to weight Cox over KM: ws={m_brier.ev_bundle['ws']}"
    )


# ---------------------------------------------------------------------------
# 3. §3.1 Complete 14-Expert Inner-Fold CATE Decoupling (Exact 0.0!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("outcome_type", ["binary", "continuous", "rmst"])
def test_v34_exact_zero_inner_and_outer_fold_cate_decoupling(outcome_type: str) -> None:
    """Reproduces Astra Appendix 3 across binary, continuous, AND RMST: EXACT 0.0 on ALL 14 experts!"""
    rng = np.random.default_rng(142)
    n = 180
    x = rng.normal(size=(n, 5))
    a = (rng.random(n) < expit(0.6 * x[:, 0])).astype("int8")
    if outcome_type == "binary":
        y = (rng.random(n) < expit(0.6 * x[:, 0] - 0.5 * x[:, 1] + 0.4 * a * x[:, 2])).astype(float)
        st = FactualStudy("audit_bin", "binary", "tabular_only", a, y, 16, x, rng.normal(size=(16, 5)))
    elif outcome_type == "continuous":
        y = 0.6 * x[:, 0] - 0.5 * x[:, 1] + 0.4 * a * x[:, 2] + rng.normal(0.0, 0.7, size=n)
        st = FactualStudy("audit_cont", "continuous", "tabular_only", a, y, 16, x, rng.normal(size=(16, 5)))
    else:
        t_raw = np.clip(rng.exponential(scale=1.2 * np.exp(-0.4 * x[:, 0] + 0.2 * a * x[:, 2])), 0.05, 1.5)
        c_raw = np.clip(rng.exponential(scale=3.0, size=n), 0.20, 1.5)
        t_obs = np.minimum(np.minimum(t_raw, c_raw), 1.0)
        ev_obs = ((t_raw <= c_raw) & (t_raw < 1.0)).astype(np.int8)
        y = t_obs.copy()
        st = FactualStudy(
            "audit_rmst", "rmst", "tabular_only", a, y, 16, x, rng.normal(size=(16, 5)),
            event_time_ctx=t_obs, event_indicator_ctx=ev_obs, rmst_horizon=1.0,
        )

    outer = u._swap_symmetric_folds(a, 5, 17) == 0
    itr = np.where(~outer)[0]
    inner = u._swap_symmetric_folds(a[itr], 3, 101) == 0

    class _Done(Exception):
        pass

    def _capture(study_in: FactualStudy) -> dict[str, np.ndarray]:
        d: dict[str, np.ndarray] = {}
        orig = u._fit_outer_fold_universe

        def _wrap(**kw):
            assert kw["fold_k"] == 0
            c0 = u._fit_cate_experts_set

            def _cap(*args, **kwargs):
                out = c0(*args, **kwargs)
                if kwargs["stage_label"] == "fold0_in0_cate":
                    for i in (4, 5, 8, 9, 15, 16, 17):
                        d[f"arg{i}"] = args[i].copy()
                    for k_nm, (v_arr, _) in out.items():
                        d[f"expert_{k_nm}"] = v_arr.copy()
                return out

            with (
                patch.object(u, "_tmle_arm_exact", wraps=u._tmle_arm_exact) as tr,
                patch.object(u, "_fit_cate_experts_set", _cap),
            ):
                res = orig(**kw)
            for i_c, call in enumerate(tr.call_args_list[:2]):
                d[f"inner_mu{1 - i_c}"] = call.args[2][inner].copy()
            d["inner_e"] = tr.call_args_list[0].args[3][inner].copy()
            for attr in ("mu0_va", "mu1_va", "e_va", "delta_va"):
                d[attr] = getattr(res, attr).copy()
            raise _Done()

        with patch.object(u, "_fit_outer_fold_universe", _wrap):
            try:
                UnifiedCausalPipelineV34(
                    n_folds=5, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1
                ).fit_predict(study_in, seed=0)
            except _Done:
                pass
        return d

    base = _capture(st)
    assert len([k for k in base if k.startswith("expert_")]) >= 12

    # 1. Outer fold-0 perturbation: EVERY captured quantity (incl mu0_va/mu1_va/e_va/delta_va) == 0.0!
    # 2. Inner fold-0 perturbation: EVERY inner_mu, inner_e, arg*, AND ALL 14 expert_* == 0.0!
    for label, indices, check_keys in (
        ("outer", np.where(outer)[0], list(base.keys())),
        ("inner", itr[inner], [k for k in base if k not in ("mu0_va", "mu1_va", "e_va", "delta_va")]),
    ):
        if outcome_type == "binary":
            z_y = y.copy()
            z_y[indices] = 1.0 - z_y[indices]
            st_pert = replace(st, Y_ctx=z_y)
        elif outcome_type == "continuous":
            z_y = y.copy()
            z_y[indices] = z_y[indices] + 7.5
            st_pert = replace(st, Y_ctx=z_y)
        else:
            z_t = st.event_time_ctx.copy()  # type: ignore[union-attr]
            z_e = st.event_indicator_ctx.copy()  # type: ignore[union-attr]
            z_t[indices] = np.clip(1.0 - z_t[indices], 0.05, 0.95)
            z_e[indices] = 1 - z_e[indices]
            st_pert = replace(st, Y_ctx=z_t, event_time_ctx=z_t, event_indicator_ctx=z_e)
        pert = _capture(st_pert)
        diffs = {k: float(np.max(np.abs(base[k] - pert[k]))) for k in check_keys}
        nonzero = {k: v for k, v in diffs.items() if v > 0.0}
        assert not nonzero, f"{outcome_type} {label} perturbation leaked into: {nonzero}"


# ---------------------------------------------------------------------------
# 4. §3.2 Continuous Midpoint-Preserving Projection & §3.3 Orthogonal R-Loss Gate
# ---------------------------------------------------------------------------


def test_v34_midpoint_preserving_projection_and_orthogonal_rloss_gate() -> None:
    """Reproduces Astra Appendix 2 projection discontinuity & misspecified-prognosis gate probes."""
    g = np.repeat([-1.0, 1.0], 100)
    h = np.tile(np.repeat([-1.0, 1.0], 50), 2)
    p = 0.5 + 0.3 * g
    a = (np.tile(np.arange(50), 4) < 50 * p).astype(float)

    def _recon(b, tau, y, psi0, psi1, kind, forced):
        return _reconstruct_deployed_arms_fold(
            b, b, b, tau, tau, tau, a, y, p, psi0, psi1,
            outcome_type=kind,
            force_constant_contrast=forced,
            skip_binary_recal=True,
            midpoint_preserving_proj=True,
        )[:2]

    # §3.3: Y=h, b=0 (misspecified prognosis), tau_true=0, candidate tau=1.2*al*g*h
    # Orthogonalized R-loss strictly increases -> MUST reject (selected_alpha == 0.0)!
    alphas = (0.0, 0.25, 0.5, 0.75, 1.0)
    dep = {al: _recon(h * 0.0, 1.2 * g * h * al, h, 0.0, 0.0, "continuous", al == 0.0) for al in alphas}
    sel_a, diag = _select_deployed_rule_oof(
        alphas, dep, a, h,
        outcome_type="continuous", z_margin=1.66, require_candidate_accepted=True,
        e_oof=p, require_orthogonal_rloss=True,
    )
    assert sel_a == 0.0, f"Misspecified-prognosis gate falsely opened: {diag}"
    for al in alphas[1:]:
        assert diag["alpha_scores"][str(al)]["orth_rloss_mean_diff"] > 0.0
        assert diag["alpha_scores"][str(al)]["orth_rloss_ok"] is False

    # §3.2: Bounded projection continuity at alpha=1e-10 + exact midpoint preservation across [0, 1e-10, 1.0]!
    b = 0.5 + 0.45 * h
    u0_0, u1_0 = _recon(b, np.full_like(b, 0.2), h, 0.3, 0.5, "binary", True)
    u0_eps, u1_eps = _recon(b, 0.2 + 1e-10 * 0.1 * g, h, 0.3, 0.5, "binary", False)
    u0_1, u1_1 = _recon(b, 0.2 + 1.0 * 0.1 * g, h, 0.3, 0.5, "binary", False)

    # Zero discontinuity at alpha -> 0+
    assert float(np.max(np.abs(u0_eps - u0_0))) < 1e-9
    assert float(np.max(np.abs(u1_eps - u1_0))) < 1e-9
    # Exact midpoint preservation across ALL alpha
    mid_0 = 0.5 * (u0_0 + u1_0)
    assert float(np.max(np.abs(0.5 * (u0_eps + u1_eps) - mid_0))) < 1e-14
    assert float(np.max(np.abs(0.5 * (u0_1 + u1_1) - mid_0))) < 1e-14
    # Exact arm moments & [0, 1] box bounds
    for m0, m1 in ((u0_0, u1_0), (u0_eps, u1_eps), (u0_1, u1_1)):
        assert float(np.mean(m0)) == pytest.approx(0.3, abs=1e-12)
        assert float(np.mean(m1)) == pytest.approx(0.5, abs=1e-12)
        assert float(np.min(m0)) >= -1e-15 and float(np.max(m1)) <= 1.0 + 1e-15
    assert float(np.std(u1_0 - u0_0)) < 1e-15
    _, _, tau_const_direct = project_midpoint_preserving_arms(
        b - 0.1, b + 0.1, b - 0.1, b + 0.1, 0.3, 0.5, is_bounded=True
    )
    assert float(np.std(tau_const_direct)) == 0.0

    # Exact treatment-swap equivariance of project_midpoint_preserving_arms
    u0_raw = b - 0.5 * (0.2 + 0.1 * g)
    u1_raw = b + 0.5 * (0.2 + 0.1 * g)
    p0_a, p1_a, t_a = project_midpoint_preserving_arms(u0_raw, u1_raw, u0_raw, u1_raw, 0.3, 0.5, is_bounded=True)
    p0_sw, p1_sw, t_sw = project_midpoint_preserving_arms(u1_raw, u0_raw, u1_raw, u0_raw, 0.5, 0.3, is_bounded=True)
    assert float(np.max(np.abs(p0_sw - p1_a))) < 1e-12
    assert float(np.max(np.abs(p1_sw - p0_a))) < 1e-12
    assert float(np.max(np.abs(t_sw + t_a))) < 1e-12


# ---------------------------------------------------------------------------
# 5. §4.3 Memory-Capped Balance MMD^2 & §6.1 Embedded Header Stripping
# ---------------------------------------------------------------------------


def test_v34_balance_mmd_cap_and_embedded_cadence_header_stripping() -> None:
    # §4.3: n=4000 capped at max_mmd_n=1500 runs fast without O(n^2) blowup
    rng = np.random.default_rng(99)
    n_big = 4000
    Z_big = rng.normal(size=(n_big, 12))
    A_big = (rng.random(n_big) < 0.5).astype(np.float64)
    e_big = np.full(n_big, 0.5, dtype=np.float64)
    bal = _compute_full_adjustment_balance_diagnostics(
        Z_big, [f"x{i}" for i in range(12)], A_big, e_big, max_mmd_n=1500
    )
    assert bal["balance_mmd_n_used"] == 1500
    assert math.isfinite(bal["balance_rbf_mmd2"]) and math.isfinite(bal["balance_rbf_mmd2_z"])

    # §6.1: Two notes with identical clinical values but distinct embedded Pre-index day / Registry ID
    # must collapse to ONE identical note under strip_embedded_headers=True!
    h1 = PatientHistory(
        notes=(
            PatientNote(-90.0, "lab", "Pre-index day -90 | Registry ID 104422 | Hgb 11.2 g/dL"),
            PatientNote(-10.0, "followup", "Pre-index day -10 | Registry ID 998811 | Hgb 11.2 g/dL"),
        )
    )
    h2 = PatientHistory(
        notes=(
            PatientNote(-3.0, "consult", "Pre-index day -3 | Registry ID 555111 | Hgb 11.2 g/dL"),
        )
    )
    st = FactualStudy(
        "cad_hdr", "continuous", "longitudinal_text_only",
        np.array([0, 1], dtype=np.int8), np.array([0.0, 1.0]), 1,
        histories_ctx=[h1, h2], histories_q=[h1],
    )
    cleaned = _strip_cadence_from_study(st, strip_embedded_headers=True)
    assert cleaned.histories_ctx is not None
    assert cleaned.histories_ctx[0] == cleaned.histories_ctx[1]
    assert len(cleaned.histories_ctx[0].notes) == 1
    assert "90" not in cleaned.histories_ctx[0].notes[0].text
    assert "104422" not in cleaned.histories_ctx[0].notes[0].text
    assert "Hgb 11.2 g/dL" in cleaned.histories_ctx[0].notes[0].text


# ---------------------------------------------------------------------------
# 6. §5.4 End-to-End 6-Spelling Platelet Unit Invariance (Astra Appendix 7)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not Path(DEFAULT_CLINICAL_ENCODER_PATH).exists(),
    reason="Local TinyOncBERT weights unavailable",
)
def test_v34_appendix7_six_platelet_unit_spellings_end_to_end() -> None:
    """Reproduces Astra Appendix 7 on V3.4: all 6 platelet unit spellings yield exact 0.0 delta & 0 reversals!"""
    r = np.random.default_rng(143)
    fmts = [
        "Baseline platelet count was {}.",
        "Repeat platelets measured {}.",
        "Platelets: {}.",
    ]

    def _hist(v: int, alt: int, idx: int) -> PatientHistory:
        val = [
            f"{v * 1000:,} cells/uL",
            f"{v} K/uL",
            f"{v} K/ul",
            f"{v} \u00d7 10\u2079/L",
            f"{v} 10*3/uL",
            f"{v} x10^3/uL",
        ][alt]
        return PatientHistory(
            notes=(
                PatientNote(-20.0, "lab", "Platelets were 200,000 cells/uL."),
                PatientNote(-1.0, "lab", fmts[idx % 3].format(val)),
            )
        )

    n = 240
    v = r.integers(120, 301, n)
    a = r.integers(0, 2, n).astype("int8")
    y = (a - 0.5) * ((v - 210.0) / 50.0) + r.normal(0.0, 0.2, n)
    tq = np.arange(120, 301, 5)
    st = FactualStudy(
        "unit6",
        "continuous",
        "longitudinal_text_only",
        a,
        y,
        6 * len(tq),
        histories_ctx=[_hist(int(x), 0, i) for i, x in enumerate(v)],
        histories_q=[_hist(int(x), alt, i) for alt in range(6) for i, x in enumerate(tq)],
    )
    p = UnifiedCausalPipelineV34(
        n_folds=3, use_neural_text=False, use_neural_numeric=True, neural_device="cpu", n_fold_jobs=1
    ).fit_predict(st, seed=0)
    assert p.extra["selected_alpha"] > 0.0
    assert p.extra["neural_numeric_active"] is True
    cs = np.split(p.cate, 6)
    tau = (tq - 210.0) / 50.0
    for alt_i, c in enumerate(cs):
        delta = float(np.max(np.abs(cs[0] - c)))
        pehe = float(np.sqrt(np.mean((c - tau) ** 2)))
        rev = int(np.sum((c < 0.0) & (tau > 0.0)))
        assert delta < 1e-8, f"Unit spelling {alt_i} diverged from baseline by {delta}"
        assert pehe < 0.15, f"Unit spelling {alt_i} PEHE too high: {pehe}"
        assert rev == 0, f"Unit spelling {alt_i} had {rev} sign reversals"


# ---------------------------------------------------------------------------
# 7. §7 Deterministic Process-Startup Fallback & Unmasked Worker Exceptions
# ---------------------------------------------------------------------------


def test_v34_appendix9_deterministic_fallback_rng_restored_and_worker_errors_propagated() -> None:
    """Reproduces Astra Appendix 9: forced ProcessPoolExecutor OSError -> exact 0.0 sequential_fallback + RNG intact."""
    r = np.random.default_rng(184)
    x = r.normal(size=(160, 6))
    q = r.normal(size=(40, 6))
    a = r.integers(2, size=160).astype(np.int8)
    y = x[:, 1] + np.tanh(x[:, 3]) + (a - 0.5) * x[:, 0] + r.normal(size=160)
    st = FactualStudy("parallel", "continuous", "tabular_only", a, y, 40, x, q)

    def _run(jobs: int):
        torch.manual_seed(1162)
        before = torch.get_rng_state().clone()
        p = UnifiedCausalPipelineV34(
            n_fold_jobs=jobs, n_folds=3, use_neural_text=False, use_neural_numeric=False
        ).fit_predict(st, seed=0)
        rng_ok = bool(torch.equal(before, torch.get_rng_state()))
        return _pred_vec(p), p.extra, rng_ok

    v_seq, ex_seq, rng_seq = _run(1)
    assert ex_seq["fold_parallel_backend"] == "sequential" and rng_seq is True

    with patch.object(u, "ProcessPoolExecutor", side_effect=OSError("process unavailable")):
        v_fb1, ex_fb1, rng_fb1 = _run(3)
        v_fb2, ex_fb2, rng_fb2 = _run(3)
    assert ex_fb1["fold_parallel_backend"] == "sequential_fallback"
    assert ex_fb2["fold_parallel_backend"] == "sequential_fallback"
    assert rng_fb1 is True and rng_fb2 is True
    assert float(np.max(np.abs(v_seq - v_fb1))) == 0.0
    assert float(np.max(np.abs(v_fb1 - v_fb2))) == 0.0
    assert any(fb.get("stage") == "outer_fold_dispatch" for fb in ex_fb1["fallbacks"])

    # Verify a real worker execution error is NEVER swallowed by the startup fallback!
    class _FailingMapPool:
        def __init__(self, *args, **kwargs):
            pass

        def submit(self, fn, *args, **kwargs):
            class _F:
                def result(self_inner):
                    return fn(*args, **kwargs)
            return _F()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def map(self, fn, iterable):
            raise RuntimeError("simulated worker fit crash")

    with patch.object(u, "ProcessPoolExecutor", _FailingMapPool):
        with pytest.raises(RuntimeError, match="simulated worker fit crash"):
            UnifiedCausalPipelineV34(
                n_fold_jobs=3, n_folds=3, use_neural_text=False, use_neural_numeric=False
            ).fit_predict(st, seed=0)
