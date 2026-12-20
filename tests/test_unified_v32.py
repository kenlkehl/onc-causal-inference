"""V3.2 Regression, Bit-for-Bit Invariance, Outer-Fold Isolation, Probes & GPU-1 Suite.

Verifies ``UnifiedCausalPipelineV32`` (``unified_causal_pipeline_v3_2``):
- Bit-for-bit ``max_diff == 0.0`` invariance of ``NestedSmallBaseline``,
  ``UnifiedCausalPipelineV3``, and ``UnifiedCausalPipelineV31`` vs frozen ``7609efd``.
- Static AST audit (0 violations), ZERO ``benchmarks`` imports, ZERO ``np.empty``,
  ZERO causally trained PFN weights or hardcoded lab regexes.
- Exact ``0.0`` outer-fold perturbation isolation (fold-0 flip & within-arm cyclic shift)
  for ``V3.2`` on note-heavy binary & continuous studies (including real frozen
  ``TinyOncBERT`` on GPU-1 when CUDA is available).
- Exact ``0.0`` query leakage, sparse-support handling, 0-events boundary CI,
  all mandatory + extended anti-cheating probes, and Gate 5 Do-No-Harm.
"""
from __future__ import annotations

import ast
from dataclasses import replace
import importlib.util
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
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
from oci.swarm_pipeline.neural_numeric import (
    DEFAULT_CLINICAL_ENCODER_PATH,
    NeuralNumericMentionEncoder,
)
from oci.swarm_pipeline.schema import FactualStudy, PatientHistory, PatientNote
import oci.swarm_pipeline.unified_v3 as u3
from oci.swarm_pipeline.unified_v3 import (
    NestedSmallBaseline,
    UnifiedCausalPipelineV3,
    UnifiedCausalPipelineV31,
    UnifiedCausalPipelineV32,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
UNIFIED_V3_PATH = REPO_ROOT / "oci" / "swarm_pipeline" / "unified_v3.py"
NEURAL_NUMERIC_PATH = REPO_ROOT / "oci" / "swarm_pipeline" / "neural_numeric.py"
FROZEN_V31_SHA = "7609efd"


def _deterministic_num_encode_fn(templates: list[str]) -> list[np.ndarray]:
    """Fast deterministic unit-vector encoder for CPU unit/probe tests."""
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
            elif any(k in low for k in ("tumor", "mass", "lesion", "diameter")):
                v = np.array([0.0, 0.0, 1.0, 0.05], dtype=np.float32)
            else:
                v = np.array([0.0, 0.0, 0.05 * (s_i + 1), 1.0], dtype=np.float32)
            rows.append(v / np.linalg.norm(v))
        out.append(np.stack(rows, axis=0))
    return out


def _make_fast_num_encoder() -> NeuralNumericMentionEncoder:
    return NeuralNumericMentionEncoder(
        use_global_cache=False,
        encode_fn=_deterministic_num_encode_fn,
        encode_fn_id="fast_det_v32",
    )


def _note_heavy_study(kind: str, n: int, *, n_q: int = 24, seed: int = 81) -> FactualStudy:
    rng = np.random.default_rng(seed)
    n_tot = n + n_q
    z1 = rng.normal(0.0, 1.0, size=n_tot)
    z2 = rng.normal(0.0, 1.0, size=n_tot)
    dz1 = rng.normal(0.0, 0.7, size=n_tot)
    hgb0 = 11.5 + 1.8 * z1
    hgb1 = hgb0 + 1.2 * dz1
    plt1 = 220000.0 + 45000.0 * z2

    hgb_ph = ["hemoglobin was {:.1f} g/dL", "Hgb: {:.1f}", "Hb fell to {:.1f}"]
    plt_ph = ["platelets {:,.0f}", "Plt count was {:,.0f}", "platelet level {:,.0f}"]
    hists: list[PatientHistory] = []
    for i in range(n_tot):
        notes = (
            PatientNote(
                day=-60.0,
                note_type="consult",
                text=f"[Day -60] Seen 2024-02-10 T2N0M0. {hgb_ph[i % 3].format(hgb0[i])}.",
            ),
            PatientNote(
                day=0.0,
                note_type="followup",
                text=f"[Day 0] {hgb_ph[(i + 1) % 3].format(hgb1[i])}; {plt_ph[i % 3].format(max(plt1[i], 30000.0))}.",
            ),
        )
        hists.append(PatientHistory(notes=notes))

    X_tab = rng.normal(size=(n_tot, 3))
    A = (rng.random(n) < expit(0.5 * z1[:n] - 0.3 * z2[:n])).astype(np.int8)
    if kind == "binary":
        Y = (rng.random(n) < expit(0.6 * z1[:n] + 0.5 * A * dz1[:n])).astype(np.float64)
    else:
        Y = 1.2 * z1[:n] - 0.6 * z2[:n] + (A - 0.5) * 1.1 * dz1[:n] + rng.normal(size=n)

    return FactualStudy(
        f"v32_{kind}",
        kind,  # type: ignore[arg-type]
        "multimodal",
        A,
        Y,
        n_q,
        X_tab[:n],
        X_tab[n:],
        histories_ctx=hists[:n],
        histories_q=hists[n:],
    )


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
def frozen_v31_module(tmp_path_factory: pytest.TempPathFactory) -> ModuleType:
    """Import frozen 7609efd unified_v3.py via git show as an isolated module."""
    src = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "show", f"{FROZEN_V31_SHA}:oci/swarm_pipeline/unified_v3.py"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    path = tmp_path_factory.mktemp("frozen_v31") / "unified_v3_frozen_7609efd.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("unified_v3_frozen_7609efd", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["unified_v3_frozen_7609efd"] = mod
    spec.loader.exec_module(mod)
    return mod


def _bit_studies() -> list[FactualStudy]:
    rng = np.random.default_rng(19)
    X, Q = rng.normal(size=(200, 6)), rng.normal(size=(24, 6))
    A = (rng.random(200) < expit(0.5 * X[:, 0])).astype(np.int8)
    Yc = np.prod(np.sign(X[:, :3]), axis=1) + (A - 0.5) * X[:, 1] + rng.normal(size=200)
    Yb = (rng.random(200) < expit(X[:, 0] + 0.5 * A * X[:, 1])).astype(float)
    T = 200.0 * np.exp(-0.4 * X[:, 0]) * rng.weibull(1.2, size=200) * np.where(A == 1, 1.3, 1.0)
    C = rng.exponential(400.0, size=200)
    t_obs, ev = np.minimum(T, C), (T <= C).astype(np.int8)
    return [
        FactualStudy("bit_c", "continuous", "tabular_only", A, Yc, 24, X, Q),
        FactualStudy("bit_b", "binary", "tabular_only", A, Yb, 24, X, Q),
        FactualStudy(
            "bit_r", "rmst", "tabular_only", A, t_obs, 24, X, Q,
            event_time_ctx=t_obs, event_indicator_ctx=ev, rmst_horizon=365.0,
        ),
    ]


# ---------------------------------------------------------------------------
# 1. Bit-for-Bit Invariance of SmallB, V3, AND V3.1 vs Frozen 7609efd
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cls_name",
    ["NestedSmallBaseline", "UnifiedCausalPipelineV3", "UnifiedCausalPipelineV31"],
)
def test_bit_for_bit_invariance_vs_frozen_7609efd(
    frozen_v31_module: ModuleType, cls_name: str
) -> None:
    """NestedSmallBaseline, V3, and V3.1 remain BIT-FOR-BIT identical (max_diff == 0.0) to 7609efd."""
    for st in _bit_studies():
        p_new = getattr(u3, cls_name)(use_neural_text=False).fit_predict(st, seed=0)
        p_old = getattr(frozen_v31_module, cls_name)(use_neural_text=False).fit_predict(st, seed=0)
        for fld in ("mu0", "mu1", "cate", "propensity_q"):
            d = float(np.max(np.abs(getattr(p_new, fld) - getattr(p_old, fld))))
            assert d == 0.0, f"{cls_name} {st.outcome_type} {fld} max_diff={d}"
        for fld in ("ate", "ate_se", "ate_ci_low", "ate_ci_high"):
            assert getattr(p_new, fld) == getattr(p_old, fld), f"{cls_name} {st.outcome_type} {fld} differs"
        assert set(p_new.extra) == set(p_old.extra), f"{cls_name} extra keys changed"
        assert p_new.extra["selected_alpha"] == p_old.extra["selected_alpha"]
        assert p_new.extra["oof_selection"] == p_old.extra["oof_selection"]


# ---------------------------------------------------------------------------
# 2. Identity, Gate Margin, Provenance & Static AST / Zero Benchmarks
# ---------------------------------------------------------------------------


def test_v32_identity_gate_and_provenance() -> None:
    est = UnifiedCausalPipelineV32(use_neural_text=False, use_neural_numeric=True)
    assert UnifiedCausalPipelineV32.name == "unified_causal_pipeline_v3_2"
    assert isinstance(est, UnifiedCausalPipelineV31)
    assert est.cate_gate_bonferroni == 1

    # Single-ray Student-t margin vs V3.1 Bonferroni=4
    t_1ray = float(sp_stats.t.ppf(0.95, df=499))
    assert est._oof_gate_margin(500) == pytest.approx(t_1ray, abs=1e-12)
    assert 1.64 < est._oof_gate_margin(500) < 1.66

    est_b4 = UnifiedCausalPipelineV32(use_neural_text=False, cate_gate_bonferroni=4)
    v31 = UnifiedCausalPipelineV31(use_neural_text=False)
    assert est_b4._oof_gate_margin(500) == pytest.approx(v31._oof_gate_margin(500), abs=1e-12)

    with pytest.raises(ValueError):
        UnifiedCausalPipelineV32(cate_gate_bonferroni=0)
    with pytest.raises(ValueError):
        UnifiedCausalPipelineV32(num_km_max_clusters=0)

    # Provenance fields on active & disabled paths
    st = _note_heavy_study("binary", 140, n_q=20, seed=9)
    p_on = UnifiedCausalPipelineV32(
        use_neural_text=False,
        use_neural_numeric=True,
        numeric_embedder=_make_fast_num_encoder(),
    ).fit_predict(st, seed=0)
    p_on.validate(st.n_q, "binary")
    req_keys = (
        "neural_numeric_active",
        "neural_numeric_model",
        "neural_numeric_weights_sha256",
        "neural_numeric_device",
        "neural_numeric_fallback_reason",
        "n_num_km_clusters_mean",
        "n_unique_masked_templates",
        "num_km_mean_coverage",
        "n_text_num_neural_cols_mean",
        "n_folds_using_neural_numeric",
        "cate_gate_bonferroni",
        "cate_gate_z_eff",
        "alpha_open",
        "cate_nonflat_after_proj",
        "tmle_boundary_infeasible",
    )
    for k in req_keys:
        assert k in p_on.extra, f"Missing V3.2 provenance key {k!r}"
    assert p_on.extra["neural_numeric_active"] is True
    assert p_on.extra["neural_numeric_fallback_reason"] is None
    assert p_on.extra["n_num_km_clusters_mean"] >= 1.5
    assert p_on.extra["n_unique_masked_templates"] >= 4
    assert p_on.extra["n_text_num_neural_cols_mean"] >= 1.0
    assert p_on.extra["n_folds_using_neural_numeric"] == 5
    assert p_on.extra["cate_gate_bonferroni"] == 1
    assert isinstance(p_on.extra["alpha_open"], bool)
    assert isinstance(p_on.extra["cate_nonflat_after_proj"], bool)
    assert p_on.extra["tmle_boundary_infeasible"] is False

    p_off = UnifiedCausalPipelineV32(use_neural_text=False, use_neural_numeric=False).fit_predict(st, seed=0)
    assert p_off.extra["neural_numeric_active"] is False
    assert p_off.extra["neural_numeric_fallback_reason"] == "disabled_by_config"


def test_v32_static_ast_zero_benchmarks_and_zero_np_empty() -> None:
    rep = audit_estimator_source([NEURAL_NUMERIC_PATH, UNIFIED_V3_PATH])
    assert rep.passed, f"AST violations: {rep.violations}"
    for pth in (NEURAL_NUMERIC_PATH, UNIFIED_V3_PATH):
        tree = ast.parse(pth.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "benchmarks" not in alias.name
            elif isinstance(node, ast.ImportFrom):
                assert "benchmarks" not in (node.module or "")
            elif isinstance(node, ast.Attribute):
                if node.attr == "empty" and isinstance(node.value, ast.Name) and node.value.id in ("np", "numpy"):
                    pytest.fail(f"Forbidden np.empty in {pth.name} line {node.lineno}")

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
# 3. Exact 0.0 Outer-Fold Perturbation Isolation (Note-Heavy Binary & Cont + GPU-1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["binary", "continuous"])
def test_v32_exact_zero_outer_fold_isolation_note_heavy(kind: str) -> None:
    st = _note_heavy_study(kind, 180, n_q=20, seed=41 if kind == "binary" else 42)
    n_min = min(int(np.sum(st.A_ctx == 0)), int(np.sum(st.A_ctx == 1)))
    K = 5 if n_min >= 20 else (3 if n_min >= 10 else 2)
    held = u3._swap_symmetric_folds(st.A_ctx, K, 17) == 0

    y_flip = st.Y_ctx.copy()
    y_flip[held] = (1.0 - y_flip[held]) if kind == "binary" else (-2.5 * y_flip[held] + 5.0)
    y_cyc = st.Y_ctx.copy()
    for arm in (0, 1):
        idx = np.where(held & (st.A_ctx == arm))[0]
        if len(idx) > 1:
            y_cyc[idx] = np.roll(y_cyc[idx], 1)

    est = UnifiedCausalPipelineV32(
        use_neural_text=False,
        use_neural_numeric=True,
        numeric_embedder=_make_fast_num_encoder(),
    )
    fk_o = _capture_fold0(est, st)
    fk_f = _capture_fold0(est, replace(st, Y_ctx=y_flip))
    fk_c = _capture_fold0(est, replace(st, Y_ctx=y_cyc))
    assert "t_plug_stack" in fk_o.cate_experts_va

    for nm, fk_p in (("flip", fk_f), ("cyclic_shift", fk_c)):
        for attr in ("e_va", "mu0_va", "mu1_va", "delta_va"):
            d = float(np.max(np.abs(getattr(fk_o, attr) - getattr(fk_p, attr))))
            assert d == 0.0, f"{kind} {nm} leaked {attr}: {d}"
        for ex in sorted(fk_o.cate_experts_va):
            d = float(np.max(np.abs(fk_o.cate_experts_va[ex] - fk_p.cate_experts_va[ex])))
            assert d == 0.0, f"{kind} {nm} leaked expert {ex}: {d}"
        for alpha in fk_o.deployed_va:
            for j in (0, 1):
                d = float(np.max(np.abs(fk_o.deployed_va[alpha][j] - fk_p.deployed_va[alpha][j])))
                assert d == 0.0, f"{kind} {nm} leaked deployed_va[{alpha}][{j}]: {d}"


@pytest.mark.skipif(
    not Path(DEFAULT_CLINICAL_ENCODER_PATH).exists(),
    reason="Local frozen TinyOncBERT checkpoint not available",
)
def test_v32_real_tinyoncbert_outer_fold_isolation_and_query_independence() -> None:
    """End-to-end real TinyOncBERT (GPU-1 when CUDA available) outer-fold 0.0 isolation & query independence."""
    import torch

    st = _note_heavy_study("binary", 120, n_q=16, seed=99)
    K = 3
    held = u3._swap_symmetric_folds(st.A_ctx, K, 17) == 0
    y_flip = st.Y_ctx.copy()
    y_flip[held] = 1.0 - y_flip[held]

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    est = UnifiedCausalPipelineV32(
        n_folds=K,
        use_neural_text=True,
        use_neural_numeric=True,
        neural_device=dev,
    )
    p_full = est.fit_predict(st, seed=0)
    p_full.validate(st.n_q, "binary")
    assert p_full.extra["neural_text_active"] is True
    assert p_full.extra["neural_numeric_active"] is True
    assert p_full.extra["n_num_km_clusters_mean"] >= 1.5

    # Exact 0.0 outer-fold flip isolation on real TinyOncBERT
    fk_o = _capture_fold0(est, st)
    fk_f = _capture_fold0(est, replace(st, Y_ctx=y_flip))
    for attr in ("e_va", "mu0_va", "mu1_va", "delta_va"):
        assert float(np.max(np.abs(getattr(fk_o, attr) - getattr(fk_f, attr)))) == 0.0
    for alpha in fk_o.deployed_va:
        for j in (0, 1):
            assert float(np.max(np.abs(fk_o.deployed_va[alpha][j] - fk_f.deployed_va[alpha][j]))) == 0.0

    # Query batch independence: single-patient query matches full query batch
    idx_q = 3
    st_one = replace(
        st,
        n_q=1,
        X_manual_q=st.X_manual_q[idx_q : idx_q + 1] if st.X_manual_q is not None else None,
        histories_q=[st.histories_q[idx_q]] if st.histories_q is not None else None,
    )
    p_one = est.fit_predict(st_one, seed=0)
    assert abs(float(p_one.mu0[0]) - float(p_full.mu0[idx_q])) < 1e-10
    assert abs(float(p_one.mu1[0]) - float(p_full.mu1[idx_q])) < 1e-10
    assert abs(float(p_one.cate[0]) - float(p_full.cate[idx_q])) < 1e-10
    assert p_one.ate == p_full.ate


# ---------------------------------------------------------------------------
# 4. Sparse Support, 0-Events Boundary CI, Mandatory Probes & Gate 5
# ---------------------------------------------------------------------------


def test_v32_sparse_support_and_zero_events_ci() -> None:
    est = UnifiedCausalPipelineV32(
        use_neural_text=False,
        use_neural_numeric=True,
        numeric_embedder=_make_fast_num_encoder(),
    )
    st = _note_heavy_study("binary", 120, n_q=16, seed=51)
    # 0 events in 120 -> boundary-aware CI covers 0.004
    st0 = replace(st, A_ctx=np.tile([0, 1], 60).astype(np.int8), Y_ctx=np.zeros(120))
    p0 = est.fit_predict(st0, seed=0)
    p0.validate(st0.n_q, "binary")
    assert p0.extra["sparse_outcome_warning"] is True
    assert p0.ate_ci_low <= 0.004 <= p0.ate_ci_high

    # 9- and 11-treated pass cleanly
    for n_arm in (9, 11):
        a_sp = (np.arange(120) < n_arm).astype(np.int8)
        p_sp = est.fit_predict(replace(st, A_ctx=a_sp, Y_ctx=(np.arange(120) % 2).astype(float)), seed=0)
        p_sp.validate(st.n_q, "binary")
        assert float(np.max(np.abs((p_sp.mu1 - p_sp.mu0) - p_sp.cate))) < 1e-12

    # min_arm < 2 abstains cleanly with V3.2 provenance intact
    p_abs = est.fit_predict(replace(st, A_ctx=(np.arange(120) == 0).astype(np.int8)), seed=0)
    assert p_abs.extra["abstained"] is True
    assert p_abs.extra["neural_numeric_active"] is False


def test_v32_mandatory_and_extended_probes_and_gate5() -> None:
    est = UnifiedCausalPipelineV32(
        use_neural_text=False,
        use_neural_numeric=True,
        numeric_embedder=_make_fast_num_encoder(),
    )
    for fn in (
        probe_treatment_swap_equivariance,
        probe_column_permutation_and_coding,
        probe_continuous_affine_equivariance,
        probe_query_batch_independence,
        probe_text_note_order_and_boilerplate_invariance,
        probe_small_n_stability,
        probe_confounded_null_and_prognostic_pair,
        probe_rmst_swap_and_horizon_equivariance,
    ):
        res = fn(est, seed=0)
        assert res.passed, f"V3.2 probe {res.name} FAILED: {res.details}"

    dnh = probe_high_dim_noise_do_no_harm(est, seed=0)
    assert dnh.details["ate_err_noisy"] <= 1.5 * dnh.details["eif_se_n"], f"V3.2 Gate5 ATE degraded: {dnh.details}"
    assert dnh.details["pehe_noisy"] < 0.42, f"V3.2 Gate5 PEHE too high: {dnh.details}"

    # Multi-block Gate 5: adding pure-noise numeric notes to a clean tabular study must not harm ATE/PEHE
    rng = np.random.default_rng(707)
    n_c, n_q = 200, 60
    X_all = rng.normal(size=(n_c + n_q, 4))
    A = (rng.random(n_c) < expit(0.6 * X_all[:n_c, 0])).astype(np.int8)
    tau_q = 0.5 + 0.9 * X_all[n_c:, 1]
    Y = 1.0 * X_all[:n_c, 0] + (A - 0.5) * (0.5 + 0.9 * X_all[:n_c, 1]) + rng.normal(size=n_c)
    st_clean = FactualStudy("g5_c", "continuous", "tabular_only", A, Y, n_q, X_all[:n_c], X_all[n_c:])
    noise_hists = [
        PatientHistory(
            notes=(
                PatientNote(
                    day=-30.0,
                    note_type="n",
                    text=f"hemoglobin was {rng.uniform(7, 15):.1f} g/dL; platelets {rng.uniform(100000, 350000):,.0f}.",
                ),
                PatientNote(
                    day=0.0,
                    note_type="n",
                    text=f"Hgb: {rng.uniform(7, 15):.1f}; tumor diameter was {rng.uniform(1, 8):.1f} cm.",
                ),
            )
        )
        for _ in range(n_c + n_q)
    ]
    st_noisy_notes = FactualStudy(
        "g5_n", "continuous", "multimodal", A, Y, n_q, X_all[:n_c], X_all[n_c:],
        histories_ctx=noise_hists[:n_c], histories_q=noise_hists[n_c:],
    )
    p_c = est.fit_predict(st_clean, seed=0)
    p_n = est.fit_predict(st_noisy_notes, seed=0)
    assert p_n.extra["neural_numeric_active"] is True
    pehe_c = float(np.sqrt(np.mean((p_c.cate - tau_q) ** 2)))
    pehe_n = float(np.sqrt(np.mean((p_n.cate - tau_q) ** 2)))
    assert pehe_n <= 1.25 * max(pehe_c, 0.20), f"Noise numeric notes hurt PEHE: {pehe_c:.3f} -> {pehe_n:.3f}"


# ---------------------------------------------------------------------------
# 5. Astra Follow-Up Audit Regressions (V3.2 Preview C Hardening)
# ---------------------------------------------------------------------------


def test_v32_astra_survival_73_74_and_all_censored_abstention() -> None:
    """Astra §2.1 & §2.2: exact unrounded RMST jump edges + honest follow-up abstention."""
    r = np.random.default_rng(71)
    x = r.normal(size=(200, 5))
    q = r.normal(size=(16, 5))
    a = np.tile([0, 1], 100).astype(np.int8)
    j = np.arange(200) // 2
    est = UnifiedCausalPipelineV32(use_neural_text=False, use_neural_numeric=False)

    # §2.1a: 365-day horizon, event at 182, early censor at 73 vs 74 (true ATE == 0)
    preds_365 = {}
    for early in (73.0, 74.0):
        t = np.where((j < 80) & (a == 1), early, np.where(j % 5 == 0, 182.0, 365.0))
        st = FactualStudy(
            f"surv_{int(early)}", "rmst", "tabular_only", a, t, 16, x, q,
            event_time_ctx=t, event_indicator_ctx=(t == 182.0).astype(np.int8), rmst_horizon=365.0,
        )
        p = est.fit_predict(st, seed=0)
        p.validate(16, "rmst", horizon=365.0)
        assert p.extra["abstained"] is False
        assert abs(p.ate) < 12.0, f"Spurious ATE on early={early}: {p.ate:.3f}"
        assert p.ate_ci_low <= 0.0 <= p.ate_ci_high, f"95% CI missed 0 on early={early}: [{p.ate_ci_low}, {p.ate_ci_high}]"
        preds_365[early] = p
    assert abs(preds_365[73.0].ate - preds_365[74.0].ate) < 1.0, (
        f"73 vs 74 jump-edge discrepancy: {preds_365[73.0].ate:.4f} vs {preds_365[74.0].ate:.4f}"
    )

    # §2.1b: Normalized horizon H=1.0, event at 0.5, early censor at 0.2 vs 0.20000000001
    preds_1 = {}
    for early in (0.2, 0.20000000001):
        t = np.where((j < 80) & (a == 1), early, np.where(j % 5 == 0, 0.5, 1.0))
        st = FactualStudy(
            "surv_norm", "rmst", "tabular_only", a, t, 16, x, q,
            event_time_ctx=t, event_indicator_ctx=(t == 0.5).astype(np.int8), rmst_horizon=1.0,
        )
        p = est.fit_predict(st, seed=0)
        p.validate(16, "rmst", horizon=1.0)
        assert abs(p.ate) < 0.035, f"Spurious ATE on early={early}: {p.ate:.6f}"
        assert p.ate_ci_low <= 0.0 <= p.ate_ci_high
        preds_1[early] = p
    assert abs(preds_1[0.2].ate - preds_1[0.20000000001].ate) < 1e-3

    # §2.2: All-censored before horizon (both H=365 at 73d and H=1.0 at 0.2) -> honest abstention
    for H, t_all in ((365.0, 73.0), (1.0, 0.2)):
        t = np.full(200, t_all, dtype=np.float64)
        st_ac = FactualStudy(
            "all_cens", "rmst", "tabular_only", a, t, 16, x, q,
            event_time_ctx=t, event_indicator_ctx=np.zeros(200, dtype=np.int8), rmst_horizon=H,
        )
        p_ac = est.fit_predict(st_ac, seed=0)
        p_ac.validate(16, "rmst", horizon=H)
        assert p_ac.extra["abstained"] is True
        assert p_ac.extra["abstention_reason"] == "insufficient_followup_support"
        assert p_ac.ate == 0.0
        assert p_ac.ate_se == H
        assert p_ac.ate_ci_low == -H and p_ac.ate_ci_high == H


def test_v32_astra_tmle_post_clip_residual_and_infeasible_flag() -> None:
    """Astra §2.3: RMST linear boundary fallback computes psi & score residual AFTER clipping."""
    y = np.array([1.1, 1.1, 0.0, 0.0], dtype=np.float64)
    a = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    mu = np.array([0.2, 0.8, 0.2, 0.8], dtype=np.float64)
    e = np.full(4, 0.5, dtype=np.float64)

    psi, mu_s, res, bhit = u3._tmle_arm_exact(
        y, a, mu, e, outcome_type="rmst", post_clip_residual=True
    )
    assert psi == pytest.approx(0.9, abs=1e-12)
    assert np.allclose(mu_s, [0.8, 1.0, 0.8, 1.0])
    assert res == pytest.approx(0.2, abs=1e-12)
    assert bhit is True

    folds = np.array([0, 1, 0, 1], dtype=np.int64)
    out = u3._honest_tmle_ate_and_ci(
        a, y, e, mu, mu, folds, outcome_type="rmst", eta_clip=0.05, post_clip_residual=True
    )
    assert out["tmle_score_residual"] == pytest.approx(0.2, abs=1e-12)
    assert out["tmle_boundary_hit"] is True
    assert out["tmle_boundary_infeasible"] is True


def test_v32_astra_small_arm_2_3_4_and_tr_only_het_activation() -> None:
    """Astra §3.2 (m=2,3 abstain cleanly; m=4 fits) & §3.1 (has_het_dir independent of va)."""
    r = np.random.default_rng(71)
    x = r.normal(size=(200, 5))
    q = r.normal(size=(16, 5))
    i = np.arange(200)
    est = UnifiedCausalPipelineV32(use_neural_text=False, use_neural_numeric=False)

    # §3.2: m=2 and m=3 abstain cleanly without RuntimeError; m=4 fits cleanly
    for m in (2, 3):
        st = FactualStudy(
            f"m_{m}", "binary", "tabular_only",
            (i < m).astype(np.int8), (i % 3 == 0).astype(float), 16, x, q,
        )
        p = est.fit_predict(st, seed=0)
        p.validate(16, "binary")
        assert p.extra["abstained"] is True
        assert p.extra["abstention_reason"] == "insufficient_arm_support_for_cv"

    st4 = FactualStudy(
        "m_4", "binary", "tabular_only",
        (i < 4).astype(np.int8), (i % 3 == 0).astype(float), 16, x, q,
    )
    p4 = est.fit_predict(st4, seed=0)
    p4.validate(16, "binary")
    assert p4.extra["abstained"] is False

    # §3.1: replacing va features with a constant vector MUST NOT flip has_het_dir or change deployed_q
    rng = np.random.default_rng(310)
    X_tr = rng.normal(size=(180, 4))
    X_va = rng.normal(size=(40, 4))
    X_q = rng.normal(size=(20, 4))
    A_tr = (rng.random(180) < 0.5).astype(np.int8)
    Y_tr = 0.8 * X_tr[:, 0] + (A_tr - 0.5) * (2.5 * X_tr[:, 1]) + rng.normal(0.0, 0.3, size=180)
    bf_tr = u3._sanitize_blocks(SimpleNamespace(blocks={"manual": X_tr}), 180)
    bf_va = u3._sanitize_blocks(SimpleNamespace(blocks={"manual": X_va}), 40)
    bf_va_const = u3._sanitize_blocks(SimpleNamespace(blocks={"manual": np.zeros_like(X_va)}), 40)
    bf_q = u3._sanitize_blocks(SimpleNamespace(blocks={"manual": X_q}), 20)

    fk_norm = u3._fit_outer_fold_universe(
        fold_k=0, bf_tr=bf_tr, bf_va=bf_va, bf_q=bf_q, A_tr_int=A_tr, Y_tr_raw=Y_tr,
        t_tr_norm=None, ev_tr=None, outcome_type="continuous", mode="full",
        alpha_grid=(0.0, 0.5, 1.0), rmst_n_bins=16, cf_trees=40, seed=0,
        continuous_midpoint_recal=True, tr_only_het_activation=True,
    )
    fk_const = u3._fit_outer_fold_universe(
        fold_k=0, bf_tr=bf_tr, bf_va=bf_va_const, bf_q=bf_q, A_tr_int=A_tr, Y_tr_raw=Y_tr,
        t_tr_norm=None, ev_tr=None, outcome_type="continuous", mode="full",
        alpha_grid=(0.0, 0.5, 1.0), rmst_n_bins=16, cf_trees=40, seed=0,
        continuous_midpoint_recal=True, tr_only_het_activation=True,
    )
    assert float(np.std(fk_norm.delta_q)) > 0.1
    assert float(np.std(fk_const.delta_va)) == 0.0
    for alpha in (0.0, 0.5, 1.0):
        for arm in (0, 1):
            d = float(np.max(np.abs(fk_norm.deployed_q[alpha][arm] - fk_const.deployed_q[alpha][arm])))
            assert d == 0.0, f"va covariates perturbed deployed_q[{alpha}][{arm}] by {d}"


def test_v32_astra_gate_rejects_unaccepted_alpha_and_nonneg_linear_recal() -> None:
    """Astra §5.2 (never deploy alpha with accepted=False) & §5.4 (non-decreasing linear recal)."""
    # §5.2: construct 100-row deployed_oof where 0.25 & 0.50 are accepted, 0.75 & 1.00 are rejected
    # even though 1.00 has slightly lower mean_diff with higher variance.
    n = 100
    A_ctx = np.tile([0.0, 1.0], n // 2)
    Y_eval = np.zeros(n, dtype=np.float64)
    mu0_0 = np.full(n, 2.0, dtype=np.float64)
    mu1_0 = np.full(n, 2.0, dtype=np.float64)  # baseline loss l0 == 4.0 everywhere

    # Let d(alpha) = la - l0:
    # For alpha=0.25: uniform improvement -0.10 (zero variance -> huge z, accepted=True)
    # For alpha=0.50: uniform improvement -0.20 (zero variance -> huge z, accepted=True)
    # For alpha=0.75: mean -0.21, high variance (se ~ 0.151 -> z ~ 1.39 < 2.24, accepted=False)
    # For alpha=1.00: mean -0.22, high variance (se ~ 0.151 -> z ~ 1.46 < 2.24, accepted=False)
    def _arms_for_loss(loss_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pf = np.sqrt(np.maximum(loss_arr, 1e-8))
        # Ensure non-constant CATE difference relative to constant path
        eps = np.linspace(-1e-4, 1e-4, n)
        return pf - eps, pf + eps

    l_025 = np.full(n, 3.90)
    l_050 = np.full(n, 3.80)
    # High-variance improvements (half rows much better, half rows worse, balanced across arms)
    alt = np.tile([1.0, 1.0, -1.0, -1.0], n // 4)
    l_075 = 3.79 + 1.5 * alt
    l_100 = 3.78 + 1.5 * alt
    deployed_oof = {
        0.0: (mu0_0, mu1_0),
        0.25: _arms_for_loss(l_025),
        0.5: _arms_for_loss(l_050),
        0.75: _arms_for_loss(l_075),
        1.0: _arms_for_loss(l_100),
    }

    # Verify old behavior would have picked 1.0 while V3.2 picks 0.5 (accepted=True)
    a_old, d_old = u3._select_deployed_rule_oof(
        (0.0, 0.25, 0.5, 0.75, 1.0), deployed_oof, A_ctx, Y_eval,
        outcome_type="continuous", z_margin=2.24, require_candidate_accepted=False,
    )
    assert d_old["alpha_scores"]["0.5"]["accepted"] is True
    assert d_old["alpha_scores"]["1.0"]["accepted"] is False
    assert a_old == 1.0

    a_new, d_new = u3._select_deployed_rule_oof(
        (0.0, 0.25, 0.5, 0.75, 1.0), deployed_oof, A_ctx, Y_eval,
        outcome_type="continuous", z_margin=2.24, require_candidate_accepted=True,
    )
    assert a_new == 0.5
    assert d_new["alpha_scores"][str(a_new)]["accepted"] is True

    # §5.4: negatively correlated continuous midpoint recalibrator MUST stay non-decreasing
    x = np.arange(100.0)
    y = -x
    in_folds = np.arange(100, dtype=np.int64) % 3
    g_map, _ = u3._fit_inner_cv_monotone_recalibrator(
        x, y, in_folds, nonneg_linear_slope=True
    )
    gx = g_map(x)
    assert np.all(np.diff(gx) >= -1e-12), f"Recalibrator reversed ranking: min diff={np.min(np.diff(gx))}"


@pytest.mark.skipif(
    not Path(DEFAULT_CLINICAL_ENCODER_PATH).exists(),
    reason="Local frozen TinyOncBERT checkpoint not available",
)
def test_v32_astra_paired_unit_substitution_end_to_end() -> None:
    """Astra §7.4 exact paired unit substitution study: cells/uL vs K/uL across 5 templates
    with real frozen TinyOncBERT MUST produce identical predictions & PEHE < 0.15 on both."""
    import torch

    templates = [
        "Platelets were {}.",
        "Platelet count: {}.",
        "CBC revealed platelets at {}.",
        "PLT checked today, {}.",
        "Repeat platelet panel yielded {}.",
    ]

    def history(val: int, alt: bool, idx: int) -> PatientHistory:
        measure = f"{val} K/uL" if alt else f"{1000 * val:,} cells/uL"
        return PatientHistory(
            notes=(
                PatientNote(day=-20.0, note_type="lab", text="Platelets were 200,000 cells/uL."),
                PatientNote(day=-1.0, note_type="lab", text=templates[idx % len(templates)].format(measure)),
            )
        )

    r = np.random.default_rng(7814)
    v = r.integers(120, 301, 240)
    a = r.integers(0, 2, 240).astype(np.int8)
    y = (a - 0.5) * ((v - 210.0) / 50.0) + r.normal(0.0, 0.2, 240)
    q = np.arange(120, 301, 5)
    tau_true = (q - 210.0) / 50.0
    st = FactualStudy(
        "unit_sub", "continuous", "longitudinal_text_only", a, y, 2 * len(q),
        histories_ctx=[history(int(x), False, i) for i, x in enumerate(v)],
        histories_q=[history(int(x), alt, i) for alt in (False, True) for i, x in enumerate(q)],
    )

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    est = UnifiedCausalPipelineV32(
        n_folds=3, use_neural_text=False, use_neural_numeric=True, neural_device=dev
    )
    p = est.fit_predict(st, seed=0)
    p.validate(2 * len(q), "continuous")

    first, second = np.split(p.cate, 2)
    max_diff = float(np.max(np.abs(first - second)))
    pehe_orig = float(np.sqrt(np.mean((first - tau_true) ** 2)))
    pehe_alt = float(np.sqrt(np.mean((second - tau_true) ** 2)))

    assert max_diff < 0.05, f"Unit substitution drift max_abs_diff={max_diff:.6f}"
    assert pehe_orig < 0.15, f"Original units PEHE={pehe_orig:.4f} >= 0.15"
    assert pehe_alt < 0.15, f"Converted K/uL units PEHE={pehe_alt:.4f} >= 0.15"
    pos_mask = tau_true > 0.0
    assert int(np.sum(pos_mask)) == 18
    assert np.all(np.sign(first[pos_mask]) == np.sign(second[pos_mask]))
    assert np.all(second[pos_mask] > 0.0)

    # Verify V3.2 extra diagnostics
    assert p.extra["alpha_open"] is True
    assert p.extra["cate_nonflat_after_proj"] is True
    assert p.extra["tmle_boundary_infeasible"] is False
    assert "n_folds_using_neural_numeric" in p.extra
