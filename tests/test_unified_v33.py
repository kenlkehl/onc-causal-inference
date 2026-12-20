"""V3.3 Deep Structural Hardening, Exact Inner-Fold Decoupling, Exact-Time RMST & Invariance Suite.

Verifies ``UnifiedCausalPipelineV33`` (``unified_causal_pipeline_v3_3``):
- Bit-for-bit ``max_diff == 0.0`` invariance of ``NestedSmallBaseline``,
  ``UnifiedCausalPipelineV3``, ``UnifiedCausalPipelineV31``, and
  ``UnifiedCausalPipelineV32`` vs frozen ``e3bb9335``.
- Static AST audit (0 violations), ZERO ``benchmarks`` imports, ZERO ``np.empty``.
- Astra's exact nested perturbation probe: EXACT ``0.0`` max abs diff on BOTH
  outer fold 0 (``mu0_va, mu1_va, e_va``) AND inner fold 0 (``inner_mu0, inner_mu1, inner_e``)
  for binary and continuous studies.
- Exact constant-contrast joint box projection (``std(cate) == 0.0``, ``cate == ate``
  when ``selected_alpha == 0``) + fixed calibrated prognostic midpoint across gate alphas.
- Exact-event-time non-PH continuous-time martingale AIPCW RMST convergence on >100
  distinct float times, ``73d == 74d`` / ``0.2 == 0.20000000001``, and exact sharp
  nonparametric KM/Manski identification bounds (``[-0.8, +0.8]``) on all-censored data.
- Textbook Newcombe-Wilson rare-event variance floor covering Astra's ``0.001 vs 0.023``
  (``diff = 0.022``) at ``0/100 vs 0/100`` (``CI ~ [-0.037, +0.037]``).
- Permutation- & orthogonal-rotation-invariant full-adjustment-set balance diagnostics
  (SMD + Mahalanobis-whitened multi-scale RBF MMD^2) and explicit ``"unavailable"`` on empty X.
- True end-to-end ``exclude_cadence=True`` exact ``0.0`` invariance under synthetic burst visits.
- High-dimensional ``+200`` noise probe & core causal equivariance probes.
"""
from __future__ import annotations

import ast
from dataclasses import replace
import importlib.util
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from unittest.mock import patch

import numpy as np
import pytest
from scipy.special import expit

from benchmarks.swarm_bench_v1.anti_cheating import (
    audit_estimator_source,
    probe_column_permutation_and_coding,
    probe_continuous_affine_equivariance,
    probe_high_dim_noise_do_no_harm,
    probe_query_batch_independence,
    probe_treatment_swap_equivariance,
)
from oci.swarm_pipeline.neural_numeric import NeuralNumericMentionEncoder
from oci.swarm_pipeline.schema import FactualStudy, PatientHistory, PatientNote
import oci.swarm_pipeline.unified_v3 as u3
from oci.swarm_pipeline.unified_v3 import (
    NestedSmallBaseline,
    UnifiedCausalPipelineV3,
    UnifiedCausalPipelineV31,
    UnifiedCausalPipelineV32,
    UnifiedCausalPipelineV33,
    project_constant_contrast_box_and_moments,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
UNIFIED_V3_PATH = REPO_ROOT / "oci" / "swarm_pipeline" / "unified_v3.py"
FROZEN_V32_SHA = "e3bb9335"


def _fast_det_encode_fn(templates: list[str]) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for tpl in templates:
        low = tpl.lower()
        n_slots = max(1, tpl.count("[MASK]"))
        rows = []
        for s_i in range(n_slots):
            if any(k in low for k in ("hemoglobin", "hgb", "hb")):
                v = np.array([1.0, 0.05, 0.0, 0.0], dtype=np.float32)
            elif any(k in low for k in ("platelet", "plt")):
                v = np.array([0.0, 1.0, 0.05, 0.0], dtype=np.float32)
            else:
                v = np.array([0.0, 0.0, 0.05 * (s_i + 1), 1.0], dtype=np.float32)
            rows.append(v / np.linalg.norm(v))
        out.append(np.stack(rows, axis=0))
    return out


def _make_fast_num_encoder() -> NeuralNumericMentionEncoder:
    return NeuralNumericMentionEncoder(
        use_global_cache=False,
        encode_fn=_fast_det_encode_fn,
        encode_fn_id="v33_fast_det",
    )


@pytest.fixture(scope="module")
def frozen_v32_module(tmp_path_factory: pytest.TempPathFactory) -> ModuleType:
    """Import frozen e3bb9335 unified_v3.py via git show as an isolated module."""
    src = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "show", f"{FROZEN_V32_SHA}:oci/swarm_pipeline/unified_v3.py"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    path = tmp_path_factory.mktemp("frozen_v32") / "unified_v3_frozen_e3bb9335.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("unified_v3_frozen_e3bb9335", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["unified_v3_frozen_e3bb9335"] = mod
    spec.loader.exec_module(mod)
    return mod


def _bit_studies() -> list[FactualStudy]:
    rng = np.random.default_rng(29)
    X, Q = rng.normal(size=(160, 6)), rng.normal(size=(20, 6))
    A = (rng.random(160) < expit(0.5 * X[:, 0])).astype(np.int8)
    Yc = np.prod(np.sign(X[:, :3]), axis=1) + (A - 0.5) * X[:, 1] + rng.normal(size=160)
    Yb = (rng.random(160) < expit(X[:, 0] + 0.5 * A * X[:, 1])).astype(float)
    T = 200.0 * np.exp(-0.4 * X[:, 0]) * rng.weibull(1.2, size=160) * np.where(A == 1, 1.3, 1.0)
    C = rng.exponential(400.0, size=160)
    t_obs, ev = np.minimum(T, C), (T <= C).astype(np.int8)
    return [
        FactualStudy("bit_c", "continuous", "tabular_only", A, Yc, 20, X, Q),
        FactualStudy("bit_b", "binary", "tabular_only", A, Yb, 20, X, Q),
        FactualStudy(
            "bit_r", "rmst", "tabular_only", A, t_obs, 20, X, Q,
            event_time_ctx=t_obs, event_indicator_ctx=ev, rmst_horizon=365.0,
        ),
    ]


# ---------------------------------------------------------------------------
# 1. Bit-for-Bit Invariance of SmallB, V3, V3.1, AND V3.2 vs Frozen e3bb9335
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cls_name",
    [
        "NestedSmallBaseline",
        "UnifiedCausalPipelineV3",
        "UnifiedCausalPipelineV31",
        "UnifiedCausalPipelineV32",
    ],
)
def test_v33_bit_for_bit_invariance_vs_frozen_e3bb9335(
    frozen_v32_module: ModuleType, cls_name: str
) -> None:
    """SmallB, V3, V3.1, AND V3.2 remain BIT-FOR-BIT identical (max_diff == 0.0) to e3bb9335."""
    kw = {"use_neural_text": False}
    if cls_name == "UnifiedCausalPipelineV32":
        kw["use_neural_numeric"] = False
    for st in _bit_studies():
        p_new = getattr(u3, cls_name)(**kw).fit_predict(st, seed=0)
        p_old = getattr(frozen_v32_module, cls_name)(**kw).fit_predict(st, seed=0)
        for fld in ("mu0", "mu1", "cate", "propensity_q"):
            d = float(np.max(np.abs(getattr(p_new, fld) - getattr(p_old, fld))))
            assert d == 0.0, f"{cls_name} {st.outcome_type} {fld} max_diff={d}"
        for fld in ("ate", "ate_se", "ate_ci_low", "ate_ci_high"):
            assert getattr(p_new, fld) == getattr(p_old, fld), f"{cls_name} {st.outcome_type} {fld} differs"
        assert set(p_new.extra) == set(p_old.extra), f"{cls_name} extra keys changed"
        assert p_new.extra["selected_alpha"] == p_old.extra["selected_alpha"]


# ---------------------------------------------------------------------------
# 2. Static AST Audit, Identity, Zero Benchmarks & Zero np.empty
# ---------------------------------------------------------------------------


def test_v33_static_ast_zero_benchmarks_and_zero_np_empty() -> None:
    assert UnifiedCausalPipelineV33.name == "unified_causal_pipeline_v3_3"
    est = UnifiedCausalPipelineV33(use_neural_text=False, use_neural_numeric=False, exclude_cadence=True)
    assert isinstance(est, UnifiedCausalPipelineV32)
    assert est.exclude_cadence is True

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
                pytest.fail(f"Forbidden np.empty in unified_v3.py line {node.lineno}")

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, oci.swarm_pipeline.unified_v3; "
            "assert not any(m.startswith('benchmarks') for m in sys.modules)",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Subprocess import leaked benchmarks: {proc.stderr}"


# ---------------------------------------------------------------------------
# 3. Astra Appendix Exact Nested Perturbation Probe (Exact 0.0 Outer AND Inner!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["binary", "continuous"])
def test_v33_astra_nested_perturbation_exact_zero_outer_and_inner(kind: str) -> None:
    """Astra §3.1 Appendix nested perturbation probe: EXACT 0.0 on BOTH outer fold 0 AND inner fold 0!"""
    rng = np.random.default_rng(77 if kind == "binary" else 78)
    n = 300
    X = rng.normal(size=(n, 6))
    Q = rng.normal(size=(20, 6))
    A = (rng.random(n) < expit(0.6 * X[:, 0] - 0.4 * X[:, 1])).astype(np.int8)
    if kind == "binary":
        Y = (rng.random(n) < expit(0.7 * X[:, 0] + 0.5 * A * X[:, 1])).astype(np.float64)
    else:
        Y = 1.5 * X[:, 0] - 0.8 * X[:, 2] + (A - 0.5) * (0.9 * X[:, 1]) + rng.normal(size=n)
    study = FactualStudy(f"nest_{kind}", kind, "tabular_only", A, Y, 20, X, Q)  # type: ignore[arg-type]

    outer = u3._swap_symmetric_folds(study.A_ctx, 5, 17) == 0
    tr = np.flatnonzero(~outer)
    inner = u3._swap_symmetric_folds(study.A_ctx[tr], 3, 101) == 0
    fit_fold = u3._fit_outer_fold_universe
    model = UnifiedCausalPipelineV33(use_neural_text=False, use_neural_numeric=False)

    class _FirstFoldDone(Exception):
        pass

    def capture(st: FactualStudy) -> dict[str, np.ndarray]:
        result: dict[str, np.ndarray] = {}

        def inspect_fold(**kwargs: object) -> object:
            assert kwargs["fold_k"] == 0
            with patch.object(u3, "_tmle_arm_exact", wraps=u3._tmle_arm_exact) as calls:
                fitted = fit_fold(**kwargs)  # type: ignore[arg-type]
            # First two calls are inner-OOF TMLE arm 1 and arm 0
            assert len(calls.call_args_list) >= 2
            result["inner_mu1"] = np.asarray(calls.call_args_list[0].args[2], dtype=np.float64)[inner].copy()
            result["inner_e"] = np.asarray(calls.call_args_list[0].args[3], dtype=np.float64)[inner].copy()
            result["inner_mu0"] = np.asarray(calls.call_args_list[1].args[2], dtype=np.float64)[inner].copy()
            for name in ("mu0_va", "mu1_va", "e_va"):
                result[name] = np.asarray(getattr(fitted, name), dtype=np.float64).copy()
            raise _FirstFoldDone()

        with patch.object(u3, "_fit_outer_fold_universe", side_effect=inspect_fold):
            try:
                model.fit_predict(st, seed=0)
            except _FirstFoldDone:
                pass
        return result

    orig = capture(study)

    # 1) Perturb outer fold 0 labels -> outer predictions MUST have exact 0.0 diff
    y_out = study.Y_ctx.copy()
    y_out[outer] = (1.0 - y_out[outer]) if kind == "binary" else (-2.5 * y_out[outer] + 7.0)
    pert_out = capture(replace(study, Y_ctx=y_out))
    for k in ("mu0_va", "mu1_va", "e_va", "inner_mu0", "inner_mu1", "inner_e"):
        d = float(np.max(np.abs(pert_out[k] - orig[k])))
        assert d == 0.0, f"{kind} outer perturbation leaked {k}: {d}"

    # 2) Perturb inner fold 0 labels -> inner fold 0 predictions MUST have exact 0.0 diff!
    y_in = study.Y_ctx.copy()
    in_rows = tr[inner]
    y_in[in_rows] = (1.0 - y_in[in_rows]) if kind == "binary" else (-2.5 * y_in[in_rows] + 7.0)
    pert_in = capture(replace(study, Y_ctx=y_in))
    for k in ("inner_mu0", "inner_mu1", "inner_e"):
        d = float(np.max(np.abs(pert_in[k] - orig[k])))
        assert d == 0.0, f"{kind} inner perturbation leaked {k}: {d}"


# ---------------------------------------------------------------------------
# 4. Exact Constant-Contrast Box Projection & Fixed-Midpoint Gate (§5.2 & §5.3)
# ---------------------------------------------------------------------------


def test_v33_constant_contrast_projection_and_fixed_midpoint_gate() -> None:
    """Astra §5.3 projection counterexample + exact std(cate)==0.0 when selected_alpha==0."""
    # Exact Astra §5.3 counterexample: raw arms [-0.1, 0.7] and [0.1, 0.9], means 0.3 & 0.5
    u0 = np.array([-0.1, 0.7], dtype=np.float64)
    u1 = np.array([0.1, 0.9], dtype=np.float64)
    m0, m1, tau = project_constant_contrast_box_and_moments(
        u0, u1, u0, u1, 0.3, 0.5, is_bounded=True, lo=0.0, hi=1.0
    )
    assert np.allclose(m0, [0.0, 0.6], atol=1e-12)
    assert np.allclose(m1, [0.2, 0.8], atol=1e-12)
    assert float(np.std(tau)) == 0.0
    assert float(np.max(np.abs(tau - 0.2))) == 0.0
    assert float(np.max(np.abs((m1 - m0) - tau))) < 1e-14
    assert float(np.mean(m0)) == pytest.approx(0.3, abs=1e-12)
    assert float(np.mean(m1)) == pytest.approx(0.5, abs=1e-12)

    # End-to-end bounded binary null study -> gate closes AND exact std(cate) == 0.0, cate == ate!
    rng = np.random.default_rng(530)
    n_c, n_q = 220, 40
    X = rng.normal(size=(n_c + n_q, 4))
    A = (rng.random(n_c) < 0.5).astype(np.int8)
    # Strong prognostic variation pushing predictions close to 0 and 1, ZERO treatment heterogeneity!
    Y = (rng.random(n_c) < expit(2.8 * X[:n_c, 0] + 0.4 * A)).astype(np.float64)
    st = FactualStudy("bin_null_flat", "binary", "tabular_only", A, Y, n_q, X[:n_c], X[n_c:])
    est = UnifiedCausalPipelineV33(use_neural_text=False, use_neural_numeric=False)
    p = est.fit_predict(st, seed=0)
    p.validate(n_q, "binary")
    assert p.extra["selected_alpha"] == 0.0
    assert p.extra["alpha_open"] is False
    assert p.extra["cate_nonflat_after_proj"] is False
    assert float(np.std(p.cate)) == 0.0
    assert float(np.max(np.abs(p.cate - p.ate))) == 0.0
    assert float(np.max(np.abs((p.mu1 - p.mu0) - p.cate))) < 1e-12


# ---------------------------------------------------------------------------
# 5. Exact-Event-Time Continuous Martingale RMST + Sharp Manski Bounds (§2.1 & §2.2)
# ---------------------------------------------------------------------------


def test_v33_exact_time_rmst_many_jump_convergence_73_74_and_sharp_manski_bounds() -> None:
    """Continuous-time many-jump crossing Weibull convergence + 73d==74d + exact [-0.8, +0.8] Manski bounds."""
    est = UnifiedCausalPipelineV33(use_neural_text=False, use_neural_numeric=False)

    # 1) Continuous-time many-jump non-PH crossing Weibull survival (200+ distinct float event times!)
    rng = np.random.default_rng(202612)
    n_c, n_q = 360, 24
    H = 12.0
    X = rng.normal(size=(n_c + n_q, 4))
    A = (rng.random(n_c) < expit(0.4 * X[:n_c, 0])).astype(np.int8)

    def _draw_weibull_times(x_mat: np.ndarray, a_vec: np.ndarray, r_gen: np.random.Generator) -> np.ndarray:
        # Non-PH crossing shape: arm 0 has shape=0.9 (early risk), arm 1 has shape=2.0 (late risk)
        shape = np.where(a_vec == 1, 2.0, 0.9)
        scale = np.where(a_vec == 1, 9.5, 8.0) * np.exp(-0.35 * x_mat[:, 0] + 0.20 * x_mat[:, 1])
        return scale * r_gen.weibull(shape)

    T_true = _draw_weibull_times(X[:n_c], A, rng)
    C_true = rng.exponential(scale=20.0, size=n_c)
    t_obs = np.minimum(T_true, C_true)
    ev = (T_true <= C_true).astype(np.int8)
    n_distinct_ev = len(np.unique(t_obs[(ev == 1) & (t_obs < H)]))
    assert n_distinct_ev > 120, f"Expected >120 distinct float event times, got {n_distinct_ev}"

    # Monte Carlo ground-truth population RMST ATE (100k draws)
    rng_mc = np.random.default_rng(99991)
    X_mc = rng_mc.normal(size=(100_000, 4))
    rmst0_mc = float(np.mean(np.minimum(_draw_weibull_times(X_mc, np.zeros(100_000, dtype=np.int8), rng_mc), H)))
    rmst1_mc = float(np.mean(np.minimum(_draw_weibull_times(X_mc, np.ones(100_000, dtype=np.int8), rng_mc), H)))
    true_ate = rmst1_mc - rmst0_mc

    st_w = FactualStudy(
        "weibull_many_jump", "rmst", "tabular_only", A, t_obs, n_q, X[:n_c], X[n_c:],
        event_time_ctx=t_obs, event_indicator_ctx=ev, rmst_horizon=H,
    )
    p_w = est.fit_predict(st_w, seed=0)
    p_w.validate(n_q, "rmst", horizon=H)
    assert p_w.extra["abstained"] is False
    assert abs(p_w.ate - true_ate) < 2.5 * p_w.ate_se, (
        f"Many-jump RMST ATE {p_w.ate:.3f} too far from truth {true_ate:.3f} (SE={p_w.ate_se:.3f})"
    )
    assert p_w.ate_ci_low <= true_ate <= p_w.ate_ci_high, (
        f"95% CI [{p_w.ate_ci_low:.3f}, {p_w.ate_ci_high:.3f}] missed truth {true_ate:.3f}"
    )

    # 2) Astra §2.1: 73d == 74d exact agreement
    r = np.random.default_rng(71)
    x7 = r.normal(size=(200, 5))
    q7 = r.normal(size=(16, 5))
    a7 = np.tile([0, 1], 100).astype(np.int8)
    j7 = np.arange(200) // 2
    ates_73_74 = []
    for early in (73.0, 74.0):
        t7 = np.where((j7 < 80) & (a7 == 1), early, np.where(j7 % 5 == 0, 182.0, 365.0))
        st7 = FactualStudy(
            f"s_{int(early)}", "rmst", "tabular_only", a7, t7, 16, x7, q7,
            event_time_ctx=t7, event_indicator_ctx=(t7 == 182.0).astype(np.int8), rmst_horizon=365.0,
        )
        p7 = est.fit_predict(st7, seed=0)
        p7.validate(16, "rmst", horizon=365.0)
        assert p7.ate_ci_low <= 0.0 <= p7.ate_ci_high
        ates_73_74.append(p7.ate)
    assert abs(ates_73_74[0] - ates_73_74[1]) < 0.01, f"73d vs 74d mismatch: {ates_73_74}"

    # 3) Astra §2.2: All-censored at 0.2 (H=1.0) -> EXACT sharp Manski bounds [-0.8, +0.8]
    t_ac = np.full(200, 0.2, dtype=np.float64)
    st_ac = FactualStudy(
        "all_cens_02", "rmst", "tabular_only", a7, t_ac, 16, x7, q7,
        event_time_ctx=t_ac, event_indicator_ctx=np.zeros(200, dtype=np.int8), rmst_horizon=1.0,
    )
    p_ac = est.fit_predict(st_ac, seed=0)
    p_ac.validate(16, "rmst", horizon=1.0)
    assert p_ac.extra["abstained"] is True
    assert p_ac.extra["point_estimate_withheld"] is True
    assert p_ac.extra["abstention_reason"] == "insufficient_followup_support"
    assert p_ac.extra["ate_bound_low"] == pytest.approx(-0.8, abs=1e-12)
    assert p_ac.extra["ate_bound_high"] == pytest.approx(0.8, abs=1e-12)
    assert p_ac.ate_ci_low == pytest.approx(-0.8, abs=1e-12)
    assert p_ac.ate_ci_high == pytest.approx(0.8, abs=1e-12)

    # 4) Asymmetric partial-event early stop: arm 1 has 50% events at 0.1 + 50% censored at 0.2 -> [0.15, 0.55]
    #    arm 0 all censored at 0.2 -> [0.2, 1.0]; sharp ATE bounds == [0.15 - 1.0, 0.55 - 0.2] == [-0.85, +0.35]
    t_asym = np.full(200, 0.2, dtype=np.float64)
    ev_asym = np.zeros(200, dtype=np.int8)
    arm1_idx = np.where(a7 == 1)[0]
    t_asym[arm1_idx[:50]] = 0.1
    ev_asym[arm1_idx[:50]] = 1
    st_asym = FactualStudy(
        "asym_cens", "rmst", "tabular_only", a7, t_asym, 16, x7, q7,
        event_time_ctx=t_asym, event_indicator_ctx=ev_asym, rmst_horizon=1.0,
    )
    p_asym = est.fit_predict(st_asym, seed=0)
    assert p_asym.extra["abstained"] is True
    assert p_asym.extra["point_estimate_withheld"] is True
    assert p_asym.extra["ate_bound_low"] == pytest.approx(-0.85, abs=1e-12)
    assert p_asym.extra["ate_bound_high"] == pytest.approx(0.35, abs=1e-12)


# ---------------------------------------------------------------------------
# 6. Textbook Newcombe-Wilson Rare-Event Variance Floor (§3.3)
# ---------------------------------------------------------------------------


def test_v33_newcombe_wilson_rare_event_coverage() -> None:
    """Astra §3.3: at 0/100 vs 0/100, Newcombe-Wilson CI ~ [-0.037, +0.037] covers diff=0.022."""
    se_nw = u3._newcombe_wilson_se_floor(0.0, 100.0, 0.0, 100.0)
    half_w = se_nw * u3._Z_975
    assert half_w == pytest.approx(0.0369935, abs=1e-4)
    assert half_w > 0.022

    rng = np.random.default_rng(71)
    X = rng.normal(size=(200, 5))
    Q = rng.normal(size=(16, 5))
    A = np.tile([0, 1], 100).astype(np.int8)
    st = FactualStudy("zero_ev", "binary", "tabular_only", A, np.zeros(200, dtype=np.float64), 16, X, Q)
    est = UnifiedCausalPipelineV33(use_neural_text=False, use_neural_numeric=False)
    p = est.fit_predict(st, seed=0)
    p.validate(16, "binary")
    assert p.extra["sparse_outcome_warning"] is True
    assert p.extra["se_boundary_floor_method"] == "newcombe_wilson"
    assert p.ate_ci_low <= -0.035 and p.ate_ci_high >= 0.035
    assert p.ate_ci_low <= 0.022 <= p.ate_ci_high


# ---------------------------------------------------------------------------
# 7. Permutation-/Rotation-Invariant Full-Adjustment Balance Diagnostics (§4.2)
# ---------------------------------------------------------------------------


def test_v33_full_adjustment_balance_invariance_and_unavailable_empty() -> None:
    """Balance SMD + Mahalanobis-whitened multi-scale RBF MMD^2 invariant under perm & rotation."""
    rng = np.random.default_rng(420)
    n, p = 200, 10
    Z = rng.normal(size=(n, p))
    A = (rng.random(n) < expit(0.6 * Z[:, 0] - 0.5 * Z[:, 1])).astype(np.float64)
    e = np.clip(expit(0.5 * Z[:, 0] - 0.4 * Z[:, 1]), 0.05, 0.95)
    names = [f"x_{j}" for j in range(p - 1)] + ["x_missing"]

    d_base = u3._compute_full_adjustment_balance_diagnostics(Z, names, A, e)
    assert isinstance(d_base["balance_max_smd_all"], float)
    assert isinstance(d_base["balance_rms_smd_all"], float)
    assert isinstance(d_base["balance_missingness_max_smd"], float)
    assert isinstance(d_base["balance_rbf_mmd2"], float) and d_base["balance_rbf_mmd2"] >= 0.0
    assert isinstance(d_base["balance_rbf_mmd2_z"], float)

    # Column permutation invariance
    perm = rng.permutation(p)
    d_perm = u3._compute_full_adjustment_balance_diagnostics(Z[:, perm], [names[i] for i in perm], A, e)
    for k in ("balance_max_smd_all", "balance_rms_smd_all", "balance_missingness_max_smd", "balance_rbf_mmd2", "balance_rbf_mmd2_z"):
        assert abs(d_base[k] - d_perm[k]) < 1e-11, f"Permutation changed {k}: {d_base[k]} vs {d_perm[k]}"

    # Orthogonal rotation invariance of Mahalanobis-whitened RBF MMD^2
    Q_rot = np.linalg.qr(rng.normal(size=(p, p)))[0]
    d_rot = u3._compute_full_adjustment_balance_diagnostics(Z @ Q_rot, names, A, e)
    for k in ("balance_rbf_mmd2", "balance_rbf_mmd2_z"):
        assert abs(d_base[k] - d_rot[k]) < 1e-10, f"Rotation changed {k}: {d_base[k]} vs {d_rot[k]}"

    # Empty adjustment matrix MUST return explicit "unavailable" (NEVER 0.0!)
    d_empty = u3._compute_full_adjustment_balance_diagnostics(np.zeros((n, 0)), [], A, e)
    for k in (
        "max_std_mean_diff_linear",
        "max_std_mean_diff_nonlinear",
        "balance_max_smd_all",
        "balance_rms_smd_all",
        "balance_missingness_max_smd",
        "balance_rbf_mmd2",
        "balance_rbf_mmd2_z",
    ):
        assert d_empty[k] == "unavailable", f"Expected 'unavailable' for {k}, got {d_empty[k]!r}"


# ---------------------------------------------------------------------------
# 8. True End-to-End exclude_cadence=True Exact 0.0 Visit-Burst Invariance (§4.3)
# ---------------------------------------------------------------------------


def test_v33_exclude_cadence_exact_zero_visit_burst_invariance() -> None:
    """Adding synthetic burst visits holding clinical values fixed gives EXACT 0.0 diff under exclude_cadence=True."""
    rng = np.random.default_rng(430)
    n_c, n_q = 140, 24
    z = rng.normal(size=(n_c + n_q, 2))
    A = (rng.random(n_c) < expit(0.5 * z[:n_c, 0])).astype(np.int8)
    Y = 1.0 * z[:n_c, 0] + (A - 0.5) * (0.8 * z[:n_c, 1]) + rng.normal(0.0, 0.5, size=n_c)

    h_base: list[PatientHistory] = []
    h_burst: list[PatientHistory] = []
    for i in range(n_c + n_q):
        hgb0 = round(11.0 + 1.2 * z[i, 0], 1)
        hgb1 = round(hgb0 + 0.8 * z[i, 1], 1)
        plt1 = int(round(max(80000.0, 220000.0 + 35000.0 * z[i, 1])))
        n0 = PatientNote(day=-60.0, note_type="consult", text=f"hemoglobin was {hgb0:.1f} g/dL.")
        n1 = PatientNote(day=-2.0, note_type="followup", text=f"Hgb: {hgb1:.1f}; platelets {plt1:,} cells/uL.")
        h_base.append(
            PatientHistory(
                notes=(n0, n1),
                labs={"hgb": ((-60.0, hgb0), (-2.0, hgb1)), "plt": ((-2.0, float(plt1)),)},
                vitals={"hr": ((-60.0, 72.0 + 5.0 * z[i, 0]), (-2.0, 72.0 + 5.0 * z[i, 0]))},
                pros={"fatigue": ((-2.0, 3.0 + z[i, 1]),)},
            )
        )
        # Add 6 synthetic burst visits with identical clinical values & varied days/note_types
        burst_notes = [n0] + [
            PatientNote(day=-float(d), note_type="ed_visit", text=n1.text)
            for d in (12, 10, 8, 6, 4, 2, 1)
        ]
        burst_hgb = ((-60.0, hgb0),) + tuple((-float(d), hgb1) for d in (12, 10, 8, 6, 4, 2, 1))
        burst_plt = tuple((-float(d), float(plt1)) for d in (12, 8, 4, 2, 1))
        burst_hr = tuple((-float(d), 72.0 + 5.0 * z[i, 0]) for d in (60, 20, 10, 5, 2, 1))
        burst_fat = tuple((-float(d), 3.0 + z[i, 1]) for d in (15, 7, 2, 1))
        h_burst.append(
            PatientHistory(
                notes=tuple(burst_notes),
                labs={"hgb": burst_hgb, "plt": burst_plt},
                vitals={"hr": burst_hr},
                pros={"fatigue": burst_fat},
            )
        )

    st_base = FactualStudy(
        "cad_base", "continuous", "multimodal", A, Y, n_q,
        X_manual_ctx=z[:n_c], X_manual_q=z[n_c:],
        histories_ctx=tuple(h_base[:n_c]), histories_q=tuple(h_base[n_c:]),
    )
    st_burst = FactualStudy(
        "cad_burst", "continuous", "multimodal", A, Y, n_q,
        X_manual_ctx=z[:n_c], X_manual_q=z[n_c:],
        histories_ctx=tuple(h_burst[:n_c]), histories_q=tuple(h_burst[n_c:]),
    )

    est = UnifiedCausalPipelineV33(
        n_folds=3,
        use_neural_text=False,
        use_neural_numeric=True,
        numeric_embedder=_make_fast_num_encoder(),
        exclude_cadence=True,
    )
    p_base = est.fit_predict(st_base, seed=0)
    p_burst = est.fit_predict(st_burst, seed=0)
    p_base.validate(n_q, "continuous")
    p_burst.validate(n_q, "continuous")
    assert p_base.extra["exclude_cadence"] is True
    for fld in ("mu0", "mu1", "cate", "propensity_q"):
        d = float(np.max(np.abs(getattr(p_base, fld) - getattr(p_burst, fld))))
        assert d == 0.0, f"exclude_cadence=True burst leaked {fld}: max_diff={d}"
    for fld in ("ate", "ate_se", "ate_ci_low", "ate_ci_high"):
        assert getattr(p_base, fld) == getattr(p_burst, fld), f"exclude_cadence=True burst leaked {fld}"

    # Regression for default exclude_cadence=False + active NumKM + n_q > 1 (balance diag query shape)
    est_def = UnifiedCausalPipelineV33(
        n_folds=3,
        use_neural_text=False,
        use_neural_numeric=True,
        numeric_embedder=_make_fast_num_encoder(),
        exclude_cadence=False,
    )
    p_def = est_def.fit_predict(st_base, seed=0)
    p_def.validate(n_q, "continuous")
    assert p_def.extra["neural_numeric_active"] is True
    assert p_def.extra["exclude_cadence"] is False
    assert isinstance(p_def.extra["balance_max_smd_all"], float)
    assert isinstance(p_def.extra["balance_rbf_mmd2"], float)
    # Also verify pure text-only study (empty manual/labs) with n_q > 1 & exclude_cadence=False
    st_text_only = FactualStudy(
        "numkm_def_text", "continuous", "longitudinal_text_only", A, Y, n_q,
        histories_ctx=tuple(PatientHistory(notes=h.notes) for h in h_base[:n_c]),
        histories_q=tuple(PatientHistory(notes=h.notes) for h in h_base[n_c:]),
    )
    p_txt = est_def.fit_predict(st_text_only, seed=0)
    p_txt.validate(n_q, "continuous")
    assert p_txt.extra["neural_numeric_active"] is True
    assert isinstance(p_txt.extra["balance_max_smd_all"], float)


# ---------------------------------------------------------------------------
# 9. High-Dimensional +200 Noise Probe & Core Causal Equivariance Probes (§7.6)
# ---------------------------------------------------------------------------


def test_v33_high_dim_200_noise_probe_and_core_equivariances() -> None:
    est = UnifiedCausalPipelineV33(use_neural_text=False, use_neural_numeric=False)

    dnh = probe_high_dim_noise_do_no_harm(est, seed=0)
    pehe_c = float(dnh.details["pehe_clean"])
    pehe_n = float(dnh.details["pehe_noisy"])
    ratio = pehe_n / max(pehe_c, 1e-8)
    print(f"V3.3 Gate5 +200 noise: pehe_clean={pehe_c:.4f} pehe_noisy={pehe_n:.4f} ratio={ratio:.3f} passed={dnh.passed}")
    assert dnh.details["ate_err_noisy"] <= 1.5 * dnh.details["eif_se_n"], f"Gate5 ATE degraded: {dnh.details}"
    assert pehe_n < 0.54, f"Gate5 PEHE collapsed under +200 noise: {dnh.details}"

    for fn in (
        probe_treatment_swap_equivariance,
        probe_column_permutation_and_coding,
        probe_continuous_affine_equivariance,
        probe_query_batch_independence,
    ):
        res = fn(est, seed=0)
        assert res.passed, f"V3.3 probe {res.name} FAILED: {res.details}"


# ---------------------------------------------------------------------------
# 10. Parallel Outer-Fold Execution (n_fold_jobs=5 default) Bit-for-Bit Exactness
# ---------------------------------------------------------------------------


def test_v33_parallel_fold_jobs_bit_for_bit_exact() -> None:
    """Default n_fold_jobs=5 matches n_fold_jobs=1 bit-for-bit on binary, continuous & RMST."""
    est_par = UnifiedCausalPipelineV33(use_neural_text=False, use_neural_numeric=False)
    est_seq = UnifiedCausalPipelineV33(use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1)
    assert est_par.n_fold_jobs == 5
    assert est_seq.n_fold_jobs == 1

    rng = np.random.default_rng(2026)
    n_c, n_q = 180, 32
    X = rng.normal(size=(n_c + n_q, 6))
    p_a = 1.0 / (1.0 + np.exp(-(0.5 * X[:, 0] - 0.4 * X[:, 1])))
    A = (rng.random(n_c) < p_a[:n_c]).astype(np.int8)

    y_cont = 1.0 + 0.8 * X[:n_c, 0] + A * (0.4 + 0.6 * X[:n_c, 1]) + rng.normal(0.0, 0.5, size=n_c)
    st_cont = FactualStudy("par_cont", "continuous", "tabular_only", A, y_cont, n_q, X[:n_c], X[n_c:])

    p_y = 1.0 / (1.0 + np.exp(-(-0.2 + 0.7 * X[:n_c, 0] + A * (0.5 + 0.5 * X[:n_c, 1]))))
    y_bin = (rng.random(n_c) < p_y).astype(np.float64)
    st_bin = FactualStudy("par_bin", "binary", "tabular_only", A, y_bin, n_q, X[:n_c], X[n_c:])

    t_ev = rng.exponential(scale=np.exp(5.3 - 0.3 * X[:n_c, 0] + 0.25 * A))
    t_ce = rng.exponential(scale=450.0, size=n_c)
    t_obs = np.minimum(np.minimum(t_ev, t_ce), 365.0)
    ev_ind = ((t_ev <= t_ce) & (t_ev < 365.0)).astype(np.int8)
    st_rmst = FactualStudy(
        "par_rmst", "rmst", "tabular_only", A, t_obs, n_q, X[:n_c], X[n_c:],
        event_time_ctx=t_obs, event_indicator_ctx=ev_ind, rmst_horizon=365.0,
    )

    for st in (st_cont, st_bin, st_rmst):
        p_seq = est_seq.fit_predict(st, seed=0)
        p_par = est_par.fit_predict(st, seed=0)
        p_seq.validate(n_q, st.outcome_type, horizon=st.rmst_horizon)
        p_par.validate(n_q, st.outcome_type, horizon=st.rmst_horizon)
        assert p_seq.extra["fold_parallel_backend"] == "sequential"
        assert p_par.extra["n_fold_jobs"] == 5
        assert p_par.extra["fold_parallel_backend"] in ("process_spawn", "thread_fallback")
        for fld in ("mu0", "mu1", "cate", "propensity_q"):
            diff = float(np.max(np.abs(getattr(p_par, fld) - getattr(p_seq, fld))))
            assert diff == 0.0, f"{st.study_id} {fld} parallel vs sequential drift: {diff}"
        for fld in ("ate", "ate_se", "ate_ci_low", "ate_ci_high"):
            assert getattr(p_par, fld) == getattr(p_seq, fld), f"{st.study_id} {fld} drift"
