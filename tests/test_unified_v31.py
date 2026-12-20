"""V3.1 Cleanliness Regression, Isolation & Diagnostic Suite.

``UnifiedCausalPipelineV31`` (name ``"unified_causal_pipeline_v3_1"``) = V3 + two strictly
fold-local, principled statistical cleanups:

1. Wart 1 (continuous arm ECE inflation on randomized nulls): the continuous pooled
   midpoint ``b(X)`` (which sets deployed arm levels ``mu_a = b +/- tau / 2``) is passed
   through an inner-CV-gated ``{identity, linear, isotonic}`` reliability map fitted ONLY
   on ``tr`` (inner-OOF midpoint vs pseudo-midpoint outcome).
2. Wart 2 (loose outer-OOF CATE gate): the fixed ``z = 0.75`` margin is replaced by a
   one-sided Bonferroni Student-t margin ``t_{1 - 0.05 / m, n - 1}`` over the ``m = 4``
   non-zero alpha grid points (``~2.24``).

This suite verifies:
- Bit-for-bit ``max_diff == 0.0`` invariance of ``NestedSmallBaseline`` and
  ``UnifiedCausalPipelineV3`` vs the frozen ``1d0a2da`` module (``git show``).
- Static AST audit (0 violations), ZERO ``benchmarks`` imports, ZERO ``np.empty``.
- Exact ``0.0`` outer-fold isolation (fold-0 flip & within-arm cyclic shift, n=400/160,
  binary AND continuous so the new recalibration path is exercised).
- 0 unwritten cells on 1-event-in-120, 9-/11-treated, abstention & input validation,
  0-events-in-200 boundary CI, unclipped RMST (0.815 / 0.5255), exact box+moment
  (0.4 / 0.6), exact joint block-ridge LOO (< 1e-12), 8 probes + Gate 5.
- Unit tests of the recalibrator (attenuated slope -> linear, S-shaped -> isotonic,
  pure noise -> never worse than identity in inner-CV MSE).
- Monte-Carlo selector test: null false-open rate of the gate (Gaussian AND asymmetric
  skew paired losses) drops from ~V3 level to <= nominal, with full power on real signal.
- End-to-end diagnostics: (i) continuous arm ECE improves on randomized interaction
  draws without inflating arm MSE; (ii) null gate opens drop on randomized, linear-
  confounded and asymmetric-skew nulls while CATE recovery is preserved on heterogeneous
  continuous, binary and non-PH RMST toys.
"""
from __future__ import annotations

import ast
from dataclasses import replace
import importlib.util
import math
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from unittest.mock import patch

import numpy as np
import pytest
from scipy import stats as sp_stats
from scipy.special import expit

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
from benchmarks.swarm_bench_v1.metrics import _weighted_ece_adaptive
from oci.swarm_pipeline.schema import FactualStudy
import oci.swarm_pipeline.unified_v3 as u3
from oci.swarm_pipeline.unified_v3 import (
    NestedSmallBaseline,
    UnifiedCausalPipelineV3,
    UnifiedCausalPipelineV31,
    compute_rmst_pseudo_outcome,
    project_joint_box_and_moments,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
UNIFIED_V3_PATH = REPO_ROOT / "oci" / "swarm_pipeline" / "unified_v3.py"
FROZEN_SHA = "1d0a2da"


def _astra_binary(n: int) -> FactualStudy:
    r = np.random.default_rng(71)
    x = r.normal(size=(n, 5))
    a = (r.random(n) < expit(0.6 * x[:, 0])).astype("int8")
    y = (r.random(n) < expit(0.6 * x[:, 0] - 0.5 * x[:, 1] + 0.4 * a * x[:, 2])).astype(float)
    return FactualStudy("audit", "binary", "tabular_only", a, y, 16, x, r.normal(size=(16, 5)))


def _continuous_interaction(n: int, seed: int = 72) -> FactualStudy:
    r = np.random.default_rng(seed)
    x = r.normal(size=(n, 6))
    a = (r.random(n) < expit(0.5 * x[:, 0])).astype("int8")
    y = np.prod(np.sign(x[:, :3]), axis=1) + 0.5 * x[:, 3] + (a - 0.5) * 0.6 * x[:, 4] + r.normal(size=n)
    return FactualStudy("audit_c", "continuous", "tabular_only", a, y, 16, x, r.normal(size=(16, 6)))


def _capture_fold0(est: object, study: FactualStudy) -> u3._OuterFoldResult:
    captured: dict[str, u3._OuterFoldResult] = {}
    orig = u3._fit_outer_fold_universe

    def _wrap(*args: object, **kwargs: object) -> u3._OuterFoldResult:
        res = orig(*args, **kwargs)  # type: ignore[arg-type]
        if kwargs.get("fold_k") == 0:
            captured["fk0"] = res
        return res

    with patch.object(u3, "_fit_outer_fold_universe", side_effect=_wrap):
        est.fit_predict(study, seed=0)  # type: ignore[attr-defined]
    return captured["fk0"]


@pytest.fixture(scope="module")
def frozen_v3_module(tmp_path_factory: pytest.TempPathFactory) -> ModuleType:
    """Import the frozen 1d0a2da unified_v3.py (via git show) as an isolated module."""
    src = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "show", f"{FROZEN_SHA}:oci/swarm_pipeline/unified_v3.py"],
        check=True, capture_output=True, text=True,
    ).stdout
    path = tmp_path_factory.mktemp("frozen") / "unified_v3_frozen_1d0a2da.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("unified_v3_frozen_1d0a2da", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["unified_v3_frozen_1d0a2da"] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Bit-for-bit invariance of NestedSmallBaseline & V3 vs frozen 1d0a2da
# ---------------------------------------------------------------------------


def _bit_studies() -> list[FactualStudy]:
    rng = np.random.default_rng(5)
    X, Q = rng.normal(size=(240, 6)), rng.normal(size=(30, 6))
    A = (rng.random(240) < expit(0.5 * X[:, 0])).astype("int8")
    Yc = np.prod(np.sign(X[:, :3]), axis=1) + (A - 0.5) * X[:, 1] + rng.normal(size=240)
    Yb = (rng.random(240) < expit(X[:, 0] + 0.5 * A * X[:, 1])).astype(float)
    T = 200.0 * np.exp(-0.4 * X[:, 0]) * rng.weibull(1.2, size=240) * np.where(A == 1, 1.3, 1.0)
    C = rng.exponential(400.0, size=240)
    t_obs, ev = np.minimum(T, C), (T <= C).astype(np.int8)
    return [
        FactualStudy("bit_c", "continuous", "tabular_only", A, Yc, 30, X, Q),
        FactualStudy("bit_b", "binary", "tabular_only", A, Yb, 30, X, Q),
        FactualStudy(
            "bit_r", "rmst", "tabular_only", A, t_obs, 30, X, Q,
            event_time_ctx=t_obs, event_indicator_ctx=ev, rmst_horizon=365.0,
        ),
    ]


@pytest.mark.parametrize("cls_name", ["NestedSmallBaseline", "UnifiedCausalPipelineV3"])
def test_bit_for_bit_invariance_vs_frozen_1d0a2da(frozen_v3_module: ModuleType, cls_name: str) -> None:
    """Default NestedSmallBaseline / V3 outputs are EXACTLY (max_diff == 0.0) those of 1d0a2da."""
    for st in _bit_studies():
        p_new = getattr(u3, cls_name)(use_neural_text=False).fit_predict(st, seed=0)
        p_old = getattr(frozen_v3_module, cls_name)(use_neural_text=False).fit_predict(st, seed=0)
        for fld in ("mu0", "mu1", "cate", "propensity_q"):
            d = float(np.max(np.abs(getattr(p_new, fld) - getattr(p_old, fld))))
            assert d == 0.0, f"{cls_name} {st.outcome_type} {fld} max_diff={d}"
        for fld in ("ate", "ate_se", "ate_ci_low", "ate_ci_high"):
            assert getattr(p_new, fld) == getattr(p_old, fld), f"{cls_name} {st.outcome_type} {fld} differs"
        assert set(p_new.extra) == set(p_old.extra), f"{cls_name} extra keys changed"
        assert p_new.extra["selected_alpha"] == p_old.extra["selected_alpha"]
        assert p_new.extra["oof_selection"] == p_old.extra["oof_selection"]


def test_v31_identity_and_defaults() -> None:
    est = UnifiedCausalPipelineV31(use_neural_text=False)
    assert UnifiedCausalPipelineV31.name == "unified_causal_pipeline_v3_1"
    assert isinstance(est, UnifiedCausalPipelineV3)
    assert UnifiedCausalPipelineV3._continuous_midpoint_recal is False
    assert NestedSmallBaseline._continuous_midpoint_recal is False
    assert UnifiedCausalPipelineV31._continuous_midpoint_recal is True
    # V3 gate margin untouched; V3.1 = one-sided Bonferroni Student-t over m = 4 grid points
    assert UnifiedCausalPipelineV3(use_neural_text=False)._oof_gate_margin(500) == 0.75
    expect = float(sp_stats.t.ppf(1.0 - 0.05 / 4.0, df=499))
    assert est._oof_gate_margin(500) == pytest.approx(expect, abs=1e-12)
    assert 2.2 < est._oof_gate_margin(500) < 2.3
    assert UnifiedCausalPipelineV31(use_neural_text=False, oof_select_z_margin=1.0)._oof_gate_margin(500) == 1.0
    with pytest.raises(ValueError):
        UnifiedCausalPipelineV31(oof_gate_level=0.7)


# ---------------------------------------------------------------------------
# 2. Static AST audit
# ---------------------------------------------------------------------------


def test_static_ast_zero_benchmarks_and_zero_np_empty() -> None:
    rep = audit_estimator_source([UNIFIED_V3_PATH])
    assert rep.passed, f"AST violations: {rep.violations}"
    tree = ast.parse(UNIFIED_V3_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "benchmarks" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            assert "benchmarks" not in (node.module or "")
        elif isinstance(node, ast.Attribute):
            if node.attr == "empty" and isinstance(node.value, ast.Name) and node.value.id in ("np", "numpy"):
                pytest.fail(f"Forbidden np.empty call at line {node.lineno}")


# ---------------------------------------------------------------------------
# 3. Exact 0.0 outer-fold isolation for V3.1 (binary AND continuous recal path)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["binary", "continuous"])
@pytest.mark.parametrize("n", [400, 160])
def test_v31_exact_zero_outer_fold_perturbation_invariance(kind: str, n: int) -> None:
    s = _astra_binary(n) if kind == "binary" else _continuous_interaction(n)
    n_min = min(int(np.sum(s.A_ctx == 0)), int(np.sum(s.A_ctx == 1)))
    K = 5 if n_min >= 20 else (3 if n_min >= 10 else 2)
    held = u3._swap_symmetric_folds(s.A_ctx, K, 17) == 0

    y_flip = s.Y_ctx.copy()
    y_flip[held] = (1.0 - y_flip[held]) if kind == "binary" else (-3.0 * y_flip[held] + 7.0)
    y_cyc = s.Y_ctx.copy()
    for arm in (0, 1):
        idx = np.where(held & (s.A_ctx == arm))[0]
        if len(idx) > 1:
            y_cyc[idx] = np.roll(y_cyc[idx], 1)

    est = UnifiedCausalPipelineV31(use_neural_text=False)
    fk_o = _capture_fold0(est, s)
    fk_f = _capture_fold0(est, replace(s, Y_ctx=y_flip))
    fk_c = _capture_fold0(est, replace(s, Y_ctx=y_cyc))
    assert "t_plug_stack" in fk_o.cate_experts_va
    if kind == "continuous":
        assert fk_o.midpoint_recal["const_path"].get("chosen") in ("identity", "linear", "isotonic")

    for nm, fk_p in (("flip", fk_f), ("cyclic_shift", fk_c)):
        for attr in ("e_va", "mu0_va", "mu1_va", "delta_va"):
            d = float(np.max(np.abs(getattr(fk_o, attr) - getattr(fk_p, attr))))
            assert d == 0.0, f"{nm} leaked {attr}: {d}"
        for ex in sorted(fk_o.cate_experts_va):
            assert float(np.max(np.abs(fk_o.cate_experts_va[ex] - fk_p.cate_experts_va[ex]))) == 0.0
        for alpha in fk_o.deployed_va:
            for j in (0, 1):
                d = float(np.max(np.abs(fk_o.deployed_va[alpha][j] - fk_p.deployed_va[alpha][j])))
                assert d == 0.0, f"{nm} leaked deployed_va[{alpha}][{j}]: {d}"
        assert fk_o.midpoint_recal == fk_p.midpoint_recal


# ---------------------------------------------------------------------------
# 4. Fold integrity, rare events, input validation
# ---------------------------------------------------------------------------


def test_v31_sparse_event_marker_9_11_treated_and_validation() -> None:
    est = UnifiedCausalPipelineV31(use_neural_text=False)
    s120 = _astra_binary(120)
    y1 = s120.Y_ctx.copy()
    y1[s120.A_ctx == 1] = 0.0
    y1[int(np.argmax(s120.A_ctx))] = 1.0
    s_1ev = replace(s120, Y_ctx=y1)

    orig_empty = np.empty
    preds = []
    for marker in (0.01, 0.99):
        def _marked(shape: object, *a: object, _m: float = marker, **k: object) -> np.ndarray:
            arr = orig_empty(shape, *a, **k)  # type: ignore[arg-type]
            if arr.dtype.kind == "f":
                arr.fill(_m)
            return arr

        with patch.object(np, "empty", _marked):
            p = est.fit_predict(s_1ev, seed=0)
            p.validate(s_1ev.n_q, "binary")
            preds.append(p)
    assert preds[0].ate == preds[1].ate
    assert float(np.max(np.abs(preds[0].mu1 - preds[1].mu1))) == 0.0
    assert float(np.max(np.abs(preds[0].mu0 - preds[1].mu0))) == 0.0

    for n_arm in (9, 11):
        a_sp = (np.arange(120) < n_arm).astype("int8")
        s_sp = replace(s120, A_ctx=a_sp, Y_ctx=(np.arange(120) % 2).astype(float))
        p_sp = est.fit_predict(s_sp, seed=0)
        p_sp.validate(s_sp.n_q, "binary")
        assert float(np.max(np.abs((p_sp.mu1 - p_sp.mu0) - p_sp.cate))) < 1e-12

    # Continuous 9-treated passes through the recalibration path cleanly
    sc = _continuous_interaction(120)
    p_c9 = est.fit_predict(replace(sc, A_ctx=(np.arange(120) < 9).astype("int8")), seed=0)
    p_c9.validate(sc.n_q, "continuous")

    p_abs = est.fit_predict(replace(s120, A_ctx=(np.arange(120) == 0).astype("int8")), seed=0)
    assert p_abs.extra["abstained"] is True and p_abs.extra["abstention_reason"] == "min_arm_lt_2"
    with pytest.raises(ValueError):
        est.fit_predict(replace(s120, A_ctx=np.zeros(120, dtype="int8")), seed=0)


def test_v31_zero_events_boundary_aware_ci() -> None:
    s = _astra_binary(200)
    s0 = replace(s, A_ctx=np.tile([0, 1], 100).astype("int8"), Y_ctx=np.zeros(200))
    p = UnifiedCausalPipelineV31(use_neural_text=False).fit_predict(s0, seed=0)
    p.validate(s0.n_q, "binary")
    assert p.extra["sparse_outcome_warning"] is True
    assert p.ate_se >= 0.009
    assert p.ate_ci_low <= 0.004 <= p.ate_ci_high
    half = p.extra["t_crit"] * p.ate_se
    assert p.ate_ci_low == pytest.approx(p.ate - half, rel=1e-9, abs=1e-12)


# ---------------------------------------------------------------------------
# 5. RMST exactness, box+moment, joint block-ridge LOO (shared exact helpers)
# ---------------------------------------------------------------------------


def test_rmst_exactness_box_moment_and_block_ridge_loo() -> None:
    edges20 = np.linspace(0.0, 1.0, 21)
    h1 = np.zeros((3, 20))
    h1[:, 1] = 0.2
    lc1 = np.zeros((3, 20))
    lc1[:, 0] = 0.9
    _, yrr1, _ = compute_rmst_pseudo_outcome(
        np.array([0.025, 0.075, 1.0]), np.array([0, 1, 0], dtype=np.int8), edges20, h1, lc1, eta_g=0.03,
    )
    assert abs(float(np.dot([0.90, 0.02, 0.08], yrr1)) - 0.815) < 1e-12

    t_wb, ev_wb = np.array([0.025, 0.051, 1.0]), np.array([0, 1, 0], dtype=np.int8)
    e_wb, l_wb = u3._build_fold_rmst_grid_and_locs(t_wb, ev_wb, max_bins=32)
    h_wb = np.zeros((3, len(e_wb) - 1))
    h_wb[:, int(np.searchsorted(e_wb, 0.051, side="left")) - 1] = 0.5
    _, yrr2, _ = compute_rmst_pseudo_outcome(
        t_wb, ev_wb, e_wb, h_wb, np.zeros_like(h_wb), bin_locs=l_wb, eta_g=0.03,
    )
    assert abs(float(np.dot([0.50, 0.25, 0.25], yrr2)) - 0.5255) < 1e-12

    tau = np.array([1.4, -0.1, -0.1, -0.1, -0.1])
    u0, u1 = 0.5 - 0.5 * tau, 0.5 + 0.5 * tau
    m0, m1, c = project_joint_box_and_moments(u0, u1, u0, u1, 0.4, 0.6, is_bounded=True)
    assert float(np.mean(m0)) == pytest.approx(0.4, abs=1e-12)
    assert float(np.mean(m1)) == pytest.approx(0.6, abs=1e-12)
    assert float(np.max(np.abs((m1 - m0) - c))) == 0.0
    assert np.all((m0 >= 0.0) & (m0 <= 1.0) & (m1 >= 0.0) & (m1 <= 1.0))

    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 28))
    Z = X[:, :3] + rng.normal(size=(60, 3))
    y = 2.0 * X[:, 0] + 2.0 * Z[:, 1] + rng.normal(size=60)
    bf = u3._BlockBundle({"manual": X, "text_svd": Z}, {"manual": [], "text_svd": []}, ("manual", "text_svd"))
    lams = [10.0, 29.2401773821]
    mod = u3._fit_joint_block_ridge(bf, y, fixed_lambdas=lams)
    errs = []
    for i in range(60):
        tr = np.arange(60) != i
        mi = u3._fit_joint_block_ridge(bf.slice_rows(tr), y[tr], fixed_lambdas=lams)
        errs.append((y[i] - mi.predict(bf.slice_rows(np.array([i])))[0]) ** 2)
    assert abs(mod.loo_mse - float(np.mean(errs))) < 1e-12


def test_v31_end_to_end_nonph_rmst() -> None:
    rng = np.random.default_rng(77)
    n_ctx, n_q, H = 360, 80, 365.0
    X_ctx, X_q = rng.standard_normal((n_ctx, 6)), rng.standard_normal((n_q, 6))
    A_ctx = (rng.random(n_ctx) < expit(0.6 * X_ctx[:, 0])).astype(np.int8)
    T0 = 260.0 * np.exp(-0.4 * X_ctx[:, 0] + 0.3 * X_ctx[:, 1]) * rng.weibull(1.6, size=n_ctx)
    T1 = 300.0 * np.exp(-0.4 * X_ctx[:, 0] + 0.5 * X_ctx[:, 2]) * rng.weibull(0.75, size=n_ctx)
    C = rng.exponential(520.0 * np.exp(-0.3 * X_ctx[:, 0]), size=n_ctx)
    T = np.where(A_ctx == 1, T1, T0)
    t_obs, ev = np.minimum(T, C), (T <= C).astype(np.int8)
    st = FactualStudy(
        "rmst_nonph", "rmst", "tabular_only", A_ctx, t_obs, n_q, X_ctx, X_q,
        event_time_ctx=t_obs, event_indicator_ctx=ev, rmst_horizon=H,
    )
    pr = UnifiedCausalPipelineV31(use_neural_text=False).fit_predict(st, seed=0)
    pr.validate(n_q, "rmst", horizon=H)
    assert float(np.max(np.abs((pr.mu1 - pr.mu0) - pr.cate))) < 1e-11
    assert 0.0 <= pr.extra["rmst_g_floor_rate"] <= 1.0


# ---------------------------------------------------------------------------
# 6. Recalibrator unit tests
# ---------------------------------------------------------------------------


def test_recalibrator_attenuated_sshaped_and_noise() -> None:
    rng = np.random.default_rng(123)
    n = 600
    folds = np.arange(n) % 3
    s = rng.normal(size=n)

    # (a) Attenuated slope: x = 0.3 * s (perfect ranking, under-dispersed) -> linear/isotonic, slope ~ 1/0.3
    y = s + 0.5 * rng.normal(size=n)
    x = 0.3 * s
    g, dg = u3._fit_inner_cv_monotone_recalibrator(x, y, folds)
    assert dg["chosen"] in ("linear", "isotonic")
    assert dg["cv_mse"][dg["chosen"]] < 0.6 * dg["cv_mse"]["identity"]
    gx = g(x)
    assert abs(float(np.cov(gx, s)[0, 1] / np.var(gx)) - 1.0) < 0.25

    # (b) S-shaped reliability curve: truth = sign(z), prediction = z^3 (monotone, non-identity)
    z = rng.normal(size=n)
    y_b = np.sign(z) + 0.3 * rng.normal(size=n)
    x_b = 0.6 * z ** 3
    g_b, d_b = u3._fit_inner_cv_monotone_recalibrator(x_b, y_b, folds)
    assert d_b["chosen"] == "isotonic"
    ece_raw = _weighted_ece_adaptive(x_b, np.sign(z))
    ece_cal = _weighted_ece_adaptive(g_b(x_b), np.sign(z))
    assert ece_cal < 0.5 * ece_raw
    # Monotone non-decreasing map, flat-clipped outside training range (no tail blowup)
    grid = np.linspace(-50.0, 50.0, 201)
    assert np.all(np.diff(g_b(grid)) >= -1e-12)
    assert float(np.max(np.abs(g_b(grid)))) <= float(np.max(np.abs(y_b))) + 1e-9

    # (c) Pure noise prediction: chosen candidate never has worse inner-CV MSE than identity
    x_c = 0.2 * rng.normal(size=n)
    y_c = rng.normal(size=n)
    _, d_c = u3._fit_inner_cv_monotone_recalibrator(x_c, y_c, folds)
    assert d_c["cv_mse"][d_c["chosen"]] <= d_c["cv_mse"]["identity"]

    # (d) Too few rows -> identity, exact copy
    g_d, d_d = u3._fit_inner_cv_monotone_recalibrator(x[:20], y[:20], folds[:20])
    assert d_d["chosen"] == "identity"
    assert np.array_equal(g_d(x[:20]), x[:20])


# ---------------------------------------------------------------------------
# 7. Monte-Carlo selector test (pure function): null false-open vs power
# ---------------------------------------------------------------------------


def _mc_gate_open_rate(z_margin: float, *, signal: float, noise: str, n_sims: int = 400, n: int = 500) -> float:
    rng = np.random.default_rng(20261220)
    alphas = (0.0, 0.25, 0.5, 0.75, 1.0)
    opens = 0
    for _ in range(n_sims):
        A = (rng.random(n) < 0.5).astype(np.float64)
        x = rng.normal(size=n)
        tau_true = signal * x
        if noise == "gauss":
            eps = rng.normal(size=n)
        else:  # arm-asymmetric heavy skew: arm 1 has E[eps] = 0 with [-1, +9] (p = 0.9, 0.1)
            eps = np.where(A > 0.5, np.where(rng.random(n) < 0.9, -1.0, 9.0) / 3.0, rng.normal(size=n))
        Y = (A - 0.5) * tau_true + eps
        # Candidate heterogeneous direction: noisy estimate of tau (pure noise when signal == 0)
        d_hat = signal * x + 0.25 * rng.normal(size=n) if signal > 0 else 0.3 * rng.normal(size=n)
        dep = {}
        for a in alphas:
            t = a * d_hat
            dep[a] = (-0.5 * t, 0.5 * t)
        sel, _ = u3._select_deployed_rule_oof(alphas, dep, A, Y, outcome_type="continuous", z_margin=z_margin)
        opens += int(sel > 0.0)
    return opens / n_sims


@pytest.mark.parametrize("noise", ["gauss", "asym_skew"])
def test_selector_null_false_open_and_power(noise: str) -> None:
    m31 = UnifiedCausalPipelineV31(use_neural_text=False)._oof_gate_margin(500)
    null_v3 = _mc_gate_open_rate(0.75, signal=0.0, noise=noise)
    null_v31 = _mc_gate_open_rate(m31, signal=0.0, noise=noise)
    pow_v31 = _mc_gate_open_rate(m31, signal=0.8, noise=noise, n_sims=100)
    print(f"\n[selector MC {noise}] null open: V3 z=0.75 -> {null_v3:.3f}, V3.1 t={m31:.3f} -> {null_v31:.3f}; power V3.1 -> {pow_v31:.2f}")
    # Observed (fixed seed): V3 ~0.11 (gauss) / ~0.15 (asym skew); V3.1 ~0.003 / ~0.005
    assert null_v3 >= 0.08, f"Expected loose V3 gate to false-open often under null: {null_v3}"
    assert null_v31 <= 0.05, f"V3.1 null false-open rate exceeds nominal family-wise 5%: {null_v31}"
    assert null_v31 <= 0.25 * null_v3
    assert pow_v31 >= 0.95, f"V3.1 lost power on real heterogeneity: {pow_v31}"


# ---------------------------------------------------------------------------
# 8. Probes + Gate 5
# ---------------------------------------------------------------------------


def test_v31_mandatory_extended_probes_and_gate5() -> None:
    est = UnifiedCausalPipelineV31(use_neural_text=False)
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
        assert res.passed, f"V3.1 probe {res.name} FAILED: {res.details}"
    dnh = probe_high_dim_noise_do_no_harm(est, seed=0)
    assert dnh.details["ate_err_noisy"] <= 1.5 * dnh.details["eif_se_n"], f"V3.1 Gate5 ATE degraded: {dnh.details}"
    assert dnh.details["pehe_noisy"] < 0.42, f"V3.1 Gate5 PEHE too high: {dnh.details}"


# ---------------------------------------------------------------------------
# 9. End-to-end diagnostics
# ---------------------------------------------------------------------------


def test_diag_continuous_arm_ece_improves_without_mse_inflation() -> None:
    """(i) Randomized interaction-noise draws (Y = S + eps, S = 3-way sign product or smooth
    3-way product): V3.1 arm ECE substantially below V3 with no arm-MSE inflation."""
    ece3, ece31, mse3, mse31 = [], [], [], []
    for d, f in enumerate((
        lambda X: np.prod(np.sign(X[:, :3]), axis=1),
        lambda X: np.prod(np.sign(X[:, :3]), axis=1),
        lambda X: X[:, 0] * X[:, 1] * X[:, 2],
    )):
        rng = np.random.default_rng(424200 + d)
        X, Q = rng.normal(size=(500, 12)), rng.normal(size=(800, 12))
        A = (rng.random(500) < 0.5).astype("int8")
        st = FactualStudy("w1", "continuous", "tabular_only", A, f(X) + rng.normal(size=500), 800, X, Q)
        Sq = f(Q)
        for cls, e_l, m_l in ((UnifiedCausalPipelineV3, ece3, mse3), (UnifiedCausalPipelineV31, ece31, mse31)):
            pr = cls(use_neural_text=False).fit_predict(st, seed=0)
            e_l.append(0.5 * (_weighted_ece_adaptive(pr.mu0, Sq) + _weighted_ece_adaptive(pr.mu1, Sq)))
            m_l.append(0.5 * (float(np.mean((pr.mu0 - Sq) ** 2)) + float(np.mean((pr.mu1 - Sq) ** 2))))
    print(f"\n[W1] ECE V3={np.round(ece3, 3)} V3.1={np.round(ece31, 3)} | MSE V3={np.round(mse3, 3)} V3.1={np.round(mse31, 3)}")
    assert float(np.mean(ece31)) < 0.75 * float(np.mean(ece3))
    assert float(np.mean(mse31)) <= 1.02 * float(np.mean(mse3))


def _null_and_het_studies() -> tuple[list[FactualStudy], list[tuple[FactualStudy, np.ndarray]]]:
    nulls: list[FactualStudy] = []
    for d in range(3):
        r = np.random.default_rng(515100 + d)
        X, Q = r.normal(size=(500, 10)), r.normal(size=(100, 10))
        A = (r.random(500) < 0.5).astype("int8")
        nulls.append(FactualStudy("rand_null", "continuous", "tabular_only", A,
                                  np.prod(np.sign(X[:, :3]), axis=1) + r.normal(size=500), 100, X, Q))
        r = np.random.default_rng(525200 + d)
        X, Q = r.normal(size=(500, 10)), r.normal(size=(100, 10))
        A = (r.random(500) < expit(0.8 * X[:, 0] - 0.6 * X[:, 1])).astype("int8")
        nulls.append(FactualStudy("lin_conf_null", "continuous", "tabular_only", A,
                                  1.0 * X[:, 0] - 0.7 * X[:, 1] + 0.5 * X[:, 2] + r.normal(size=500), 100, X, Q))
        r = np.random.default_rng(535300 + d)
        X, Q = r.normal(size=(600, 10)), r.normal(size=(100, 10))
        A = (r.random(600) < expit(0.6 * X[:, 0])).astype("int8")
        sc1 = 0.5 + 0.5 * (X[:, 2] > 0.0)
        eps = np.where(A == 1, sc1 * np.where(r.random(600) < 0.9, -1.0, 9.0), r.normal(size=600))
        nulls.append(FactualStudy("asym_skew_null", "continuous", "tabular_only", A,
                                  0.8 * X[:, 0] - 0.5 * X[:, 1] + eps, 100, X, Q))

    hets: list[tuple[FactualStudy, np.ndarray]] = []
    r = np.random.default_rng(545400)
    X, Q = r.normal(size=(500, 10)), r.normal(size=(200, 10))
    A = (r.random(500) < expit(0.6 * X[:, 0] - 0.4 * X[:, 1])).astype("int8")
    tf = lambda Z: 0.2 + 0.7 * Z[:, 2] - 0.5 * Z[:, 3]  # noqa: E731
    Y = 0.8 * X[:, 0] - 0.5 * X[:, 1] + (A - 0.5) * tf(X) + r.normal(size=500)
    hets.append((FactualStudy("het_cont", "continuous", "tabular_only", A, Y, 200, X, Q), tf(Q)))
    r = np.random.default_rng(555500)
    X, Q = r.normal(size=(600, 10)), r.normal(size=(200, 10))
    A = (r.random(600) < expit(0.6 * X[:, 0] - 0.4 * X[:, 1])).astype("int8")
    eta = lambda Z, a: 0.4 * Z[:, 0] - 0.4 * Z[:, 1] + (a - 0.5) * 1.4 * Z[:, 2]  # noqa: E731
    Y = (r.random(600) < expit(eta(X, A))).astype(float)
    hets.append((FactualStudy("het_bin", "binary", "tabular_only", A, Y, 200, X, Q),
                 expit(eta(Q, 1.0)) - expit(eta(Q, 0.0))))
    r = np.random.default_rng(565600)
    n, H = 500, 365.0
    X, Q = r.normal(size=(n, 8)), r.normal(size=(200, 8))
    A = (r.random(n) < expit(0.5 * X[:, 0])).astype(np.int8)
    T0 = 250.0 * np.exp(-0.3 * X[:, 0]) * r.weibull(1.5, size=n)
    T1 = 250.0 * np.exp(-0.3 * X[:, 0] + 0.9 * X[:, 2]) * r.weibull(0.8, size=n)
    T = np.where(A == 1, T1, T0)
    C = r.exponential(600.0, size=n)
    t_obs, ev = np.minimum(T, C), (T <= C).astype(np.int8)
    st_r = FactualStudy("het_rmst", "rmst", "tabular_only", A, t_obs, 200, X, Q,
                        event_time_ctx=t_obs, event_indicator_ctx=ev, rmst_horizon=H)
    hets.append((st_r, Q[:, 2]))  # monotone proxy: treated RMST gain increases in x2
    return nulls, hets


def _would_open(sel_diag: dict, z_margin: float) -> bool:
    for v in sel_diag["alpha_scores"].values():
        if v.get("arms_ok", False) and v["mean_diff"] < -z_margin * v.get("se_diff", 0.0) and v["mean_diff"] < 0.0:
            return True
    return False


def test_diag_null_gate_specificity_and_het_cate_power() -> None:
    """(ii) Null gate false-opens drop on randomized, linear-confounded & asymmetric-skew nulls,
    while V3.1 still opens and recovers CATE on heterogeneous continuous, binary and RMST toys."""
    est = UnifiedCausalPipelineV31(use_neural_text=False)
    nulls, hets = _null_and_het_studies()
    v3_rule_opens, v31_opens, null_sds = 0, 0, []
    for st in nulls:
        pr = est.fit_predict(st, seed=0)
        v31_opens += int(pr.extra["selected_alpha"] > 0.0)
        v3_rule_opens += int(_would_open(pr.extra["oof_selection"], 0.75))
        null_sds.append(float(np.std(pr.cate)))
    print(f"\n[W2 nulls] V3.1 opens={v31_opens}/{len(nulls)} vs z=0.75 rule opens={v3_rule_opens}/{len(nulls)}; cate_sd={np.round(null_sds, 4)}")
    assert v31_opens <= 1, f"V3.1 false-opened {v31_opens}/{len(nulls)} nulls"
    assert v31_opens <= v3_rule_opens
    for st, truth in hets:
        pr = est.fit_predict(st, seed=0)
        corr = float(sp_stats.spearmanr(pr.cate, truth)[0])
        print(f"[W2 het] {st.study_id}: alpha={pr.extra['selected_alpha']} spearman={corr:.3f} cate_sd={np.std(pr.cate):.4f}")
        assert pr.extra["selected_alpha"] > 0.0, f"V3.1 lost CATE gate power on {st.study_id}"
        assert corr > 0.5, f"V3.1 CATE recovery too weak on {st.study_id}: {corr}"
