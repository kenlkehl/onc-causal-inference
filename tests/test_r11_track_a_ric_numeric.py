"""Pure-synthetic unit, invariance, anti-leakage, persistence, and E2E tests for Round 11 Track A.

Covers:
  - R11-04: K=5 low-DOF orthogonalized cross-modal bilinear discovery, additive-LOO targets,
            sign-symmetric joint (A, Y_perp) confounder conjunction, & nonlinear Tan Riesz.
  - Non-F4 Breadth Guard: collinear simplex deduplication, paired-deviance e_null gating,
            Riesz paired-Tan z-gating, and quadratic/ESS-lift OAL guard.
  - R11-07: Adaptive 2-level hierarchical numeric-note pooling (single-unit paraphrase +
            longitudinal linear delta + mixed-SI multi-analyte + small-vocab ng/L + signed val <= 0).
  - Strict Contract: 0 AST violations, 0 hygiene violations, bit-exact archival defaults,
            exact 0.0 query-batch independence, swap/affine/col-perm/note-order/RMST-scale
            invariances, .fit()/.save()/.load()/.predict() 0.0 ULP parity, strict v3 digest.

STRICTLY PURE SYNTHETIC — ZERO benchmark suite or dev/sealed data imports or access.
"""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import tempfile

import numpy as np
from scipy.special import expit
from sklearn.linear_model import RidgeCV

from benchmarks.swarm_bench_v1.anti_cheating import audit_estimator_source
from oci.swarm_pipeline.feasibility import (
    _dropped_propensity_resid_coupling_z,
    fit_fold_local_oal_propensity_blend,
)
from oci.swarm_pipeline.neural_numeric import (
    NeuralNumericMentionEncoder,
    fit_transform_fold_num_km,
)
from oci.swarm_pipeline.round3_components import (
    fit_crossfit_xmodal_bilinear_features,
    fit_strict_additive_loo_residual,
)
from oci.swarm_pipeline.schema import (
    FactualStudy,
    PatientHistory,
    PatientNote,
    QueryCohort,
)
from oci.swarm_pipeline.unified_v3 import (
    UnifiedCausalPipelineV35,
    _fit_simplex_weights,
)


def _rand_orth(rng: np.random.Generator, d: int) -> np.ndarray:
    Q, R = np.linalg.qr(rng.normal(size=(d, d)))
    s = np.sign(np.diag(R))
    s[s == 0.0] = 1.0
    return np.ascontiguousarray(Q * s[None, :], dtype=np.float64)


def _load_hygiene_module(repo: Path):
    hyg_path = repo / ".agents" / "skills" / "causal-round-iteration" / "scripts" / "check_round_hygiene.py"
    spec = importlib.util.spec_from_file_location("_r11_check_round_hygiene", hyg_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _auroc_binary(y: np.ndarray, scores: np.ndarray) -> float:
    yb = np.asarray(y, dtype=np.float64) >= 0.5
    pos = scores[yb]
    neg = scores[~yb]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    cmp = (pos[:, None] > neg[None, :]).astype(np.float64) + 0.5 * (pos[:, None] == neg[None, :]).astype(np.float64)
    return float(np.mean(cmp))


# ---------------------------------------------------------------------------
# 1. Static Hygiene, AST Audit, Entrypoint Contracts & Archival Config Digests
# ---------------------------------------------------------------------------


def test_r11_track_a_hygiene_ast_and_entrypoint_parity() -> None:
    repo = Path(__file__).resolve().parents[1]
    modified_files = [
        repo / "oci" / "swarm_pipeline" / fn
        for fn in (
            "unified_v3.py",
            "round3_components.py",
            "neural_numeric.py",
            "feasibility.py",
            "fitted_predict.py",
            "persistence.py",
        )
    ]
    rep = audit_estimator_source([str(p) for p in modified_files])
    assert rep.passed and rep.violations == [], f"AST violations: {rep.violations}"

    for p in modified_files:
        src = p.read_text(encoding="utf-8")
        assert "np.empty(" not in src, f"Forbidden np.empty( in {p.name}"
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("benchmarks"), f"Forbidden benchmarks import in {p.name}"
                    assert alias.name not in ("pickle", "copyreg"), f"Forbidden {alias.name} import in {p.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("benchmarks"), f"Forbidden benchmarks import in {p.name}"
                assert mod not in ("pickle", "copyreg"), f"Forbidden {mod} import in {p.name}"

    # Verify all R11 flags default to False on promoted default & archival presets
    p_def = UnifiedCausalPipelineV35()
    p_r10 = UnifiedCausalPipelineV35.round10_unified()
    p_r9 = UnifiedCausalPipelineV35.round9_unified()
    p_base = UnifiedCausalPipelineV35.v35_base()
    for est in (p_def, p_r10, p_r9, p_base):
        assert est.use_r11_xmodal_k5_riesz is False
        assert est.use_r11_ate_breadth_guard is False
        assert est.use_r11_hier_numkm is False

    # Verify exact preserved canonical config digests via check_round_hygiene AST preset checker
    hyg = _load_hygiene_module(repo)
    presets, p_errs = hyg._compute_ast_v35_presets(
        repo / "oci" / "swarm_pipeline" / "unified_v3.py",
        expected_default_preset="round10_unified",
    )
    assert p_errs == [], f"Unexpected preset AST errors: {p_errs}"
    assert presets["init_sha"] == hyg.FROZEN_R10_DEFAULT_CONFIG_SHA256
    assert presets["round10_unified_sha"] == hyg.FROZEN_R10_DEFAULT_CONFIG_SHA256
    assert presets["round9_unified_sha"] == hyg.FROZEN_R9_DEFAULT_CONFIG_SHA256
    assert presets["v35_base_sha"] == hyg.FROZEN_V35_DEFAULT_CONFIG_SHA256

    # Legacy R10 persistence archive byte-identity: False use_r11_* keys omitted from _export_estimator_config
    cfg_r10 = p_r10._export_estimator_config()
    assert not any(k.startswith("use_r11_") for k in cfg_r10), f"False R11 keys leaked into R10 config: {cfg_r10}"

    # Verify round11_unified() activates all 3 Track A flags cleanly & honors exclude_cadence
    p_r11 = UnifiedCausalPipelineV35.round11_unified()
    assert p_r11.use_r11_xmodal_k5_riesz is True
    assert p_r11.use_r11_ate_breadth_guard is True
    assert p_r11.use_r11_hier_numkm is True
    assert p_r11.use_r10_xmodal_bilin is True
    assert p_r11.use_r10_scale_aware_numkm is True
    assert p_r11.use_cross_modal_riesz is True
    assert p_r11.encounter_mode == "sequence"
    cfg_r11 = p_r11._export_estimator_config()
    assert cfg_r11["use_r11_xmodal_k5_riesz"] is True
    assert cfg_r11["use_r11_ate_breadth_guard"] is True
    assert cfg_r11["use_r11_hier_numkm"] is True

    p_r11_nc = UnifiedCausalPipelineV35.round11_unified(exclude_cadence=True)
    assert p_r11_nc.exclude_cadence is True
    assert p_r11_nc.encounter_mode == "off"


# ---------------------------------------------------------------------------
# 2. R11-04: K=5 Low-DOF Orthog Cross-Modal Bilinear & Joint Conjunction Gate
# ---------------------------------------------------------------------------


def test_r11_04_k5_lowdof_orthog_joint_conjunction_and_invariances() -> None:
    # A) Additive-LOO residual exact O(d) invariance & c < 0 affine sign-flip
    rng = np.random.default_rng(11040)
    n_tr, n_va, d = 240, 120, 20
    Xa = rng.normal(size=(n_tr + n_va, d))
    Xb = rng.normal(size=(n_tr + n_va, d))
    wa = rng.normal(size=d); wa /= np.linalg.norm(wa)
    wb = rng.normal(size=d); wb /= np.linalg.norm(wb)
    u = rng.normal(size=d); u /= np.linalg.norm(u)
    v = rng.normal(size=d); v /= np.linalg.norm(v)
    zc = (Xa @ u) * (Xb @ v)
    y_cont = 2.0 * (Xa[:n_tr] @ wa) - 1.8 * (Xb[:n_tr] @ wb) + 1.5 * zc[:n_tr] + 0.5 * rng.normal(size=n_tr)

    Ra = _rand_orth(rng, d)
    Rb = _rand_orth(rng, d)
    r_loo = fit_strict_additive_loo_residual([("mA", Xa[:n_tr]), ("mB", Xb[:n_tr])], y_cont, is_binary=False)
    r_loo_rot = fit_strict_additive_loo_residual([("mA", Xa[:n_tr] @ Ra), ("mB", Xb[:n_tr] @ Rb)], y_cont, is_binary=False)
    r_loo_neg = fit_strict_additive_loo_residual([("mA", Xa[:n_tr]), ("mB", Xb[:n_tr])], -2.5 * y_cont + 4.0, is_binary=False)
    assert r_loo is not None and r_loo_rot is not None and r_loo_neg is not None
    assert float(np.max(np.abs(r_loo - r_loo_rot))) < 1e-10
    assert float(np.max(np.abs(r_loo_neg + 2.5 * r_loo))) < 1e-10

    # B) Detection & correlation gain of R11 K=5 + low-DOF orthog over R10 K=2 at d=24, n_tr=240
    corrs_r10, corrs_r11 = [], []
    for seed in range(6):
        rg = np.random.default_rng(11100 + seed)
        d24 = 24
        A1 = rg.normal(size=(240 + 160, d24))
        B1 = rg.normal(size=(240 + 160, d24))
        C1 = rg.normal(size=(240 + 160, d24))
        u1 = rg.normal(size=d24); u1 /= np.linalg.norm(u1)
        v1 = rg.normal(size=d24); v1 /= np.linalg.norm(v1)
        q1 = (A1 @ u1) * (B1 @ v1)
        y1 = 1.6 * q1[:240] + 0.8 * (A1[:240, 0] - B1[:240, 1]) + rg.normal(size=240)
        pt = [("mA", A1[:240]), ("mB", B1[:240]), ("mC", C1[:240])]
        pv = [("mA", A1[240:]), ("mB", B1[240:]), ("mC", C1[240:])]
        t_loo = fit_strict_additive_loo_residual(pt, y1, is_binary=False)
        assert t_loo is not None
        r10 = fit_crossfit_xmodal_bilinear_features(pt, [pv], [y1], max_out_features=4, use_r11_k5=False)
        r11 = fit_crossfit_xmodal_bilinear_features(pt, [pv], [t_loo], max_out_features=4, use_r11_k5=True)
        c10 = max((abs(float(np.corrcoef(r10[1][0][:, j], q1[240:])[0, 1])) for j in range(r10[1][0].shape[1])), default=0.0)
        c11 = max((abs(float(np.corrcoef(r11[1][0][:, j], q1[240:])[0, 1])) for j in range(r11[1][0].shape[1])), default=0.0)
        corrs_r10.append(c10)
        corrs_r11.append(c11)
    assert float(np.mean(corrs_r11)) > float(np.mean(corrs_r10)) + 0.08, (
        f"Expected R11 K=5 + low-DOF orthog to beat R10: {np.mean(corrs_r11):.3f} vs {np.mean(corrs_r10):.3f}"
    )

    # C) Joint (A, Y_perp) confounder conjunction: exact swap, Y-flip, O(d), & query-batch invariances!
    A_bin = (rng.uniform(size=n_tr) < expit(1.5 * zc[:n_tr])).astype(np.float64)
    Y_bin = (rng.uniform(size=n_tr) < expit(2.0 * zc[:n_tr])).astype(np.float64)
    pt_j = [("mA", Xa[:n_tr]), ("mB", Xb[:n_tr])]
    pv_j = [("mA", Xa[n_tr:]), ("mB", Xb[n_tr:])]
    rA = fit_strict_additive_loo_residual(pt_j, A_bin, is_binary=True)
    rY = fit_strict_additive_loo_residual(pt_j, Y_bin, is_binary=True)
    assert rA is not None and rY is not None
    res_j = fit_crossfit_xmodal_bilinear_features(pt_j, [pv_j], [rA], use_r11_k5=True, joint_gate_pair=(rA, rY))
    res_sw = fit_crossfit_xmodal_bilinear_features(pt_j, [pv_j], [-rA], use_r11_k5=True, joint_gate_pair=(-rA, rY))
    res_yf = fit_crossfit_xmodal_bilinear_features(pt_j, [pv_j], [rA], use_r11_k5=True, joint_gate_pair=(rA, -rY))
    res_rot = fit_crossfit_xmodal_bilinear_features(
        [("mA", Xa[:n_tr] @ Ra), ("mB", Xb[:n_tr] @ Rb)],
        [[("mA", Xa[n_tr:] @ Ra), ("mB", Xb[n_tr:] @ Rb)]],
        [rA],
        use_r11_k5=True,
        joint_gate_pair=(rA, rY),
    )
    Q_j = res_j[1][0]
    assert Q_j.shape[1] >= 1, "Joint (A, Y_perp) conjunction should detect binary F4 confounder"
    assert abs(float(np.corrcoef(Q_j[:, 0], zc[n_tr:])[0, 1])) >= 0.35
    assert float(np.max(np.abs(Q_j - res_sw[1][0]))) == 0.0
    assert float(np.max(np.abs(Q_j - res_yf[1][0]))) == 0.0
    assert float(np.max(np.abs(Q_j - res_rot[1][0]))) < 1e-11
    # Exact 0.0 query-batch independence via CrossModalBilinearModel.transform
    mdl = res_j[4]["model"]
    q_one, _ = mdl.transform([("mA", Xa[n_tr : n_tr + 1]), ("mB", Xb[n_tr : n_tr + 1])])
    assert float(np.max(np.abs(q_one - Q_j[:1]))) == 0.0

    # D) Null / Strong-IV / Unmeasured-Confounding rejection of joint conjunction gate
    iv_hits, unm_hits = 0, 0
    for s in range(12):
        rg = np.random.default_rng(11200 + s)
        A2 = rg.normal(size=(240, 20))
        B2 = rg.normal(size=(240, 20))
        u2 = rg.normal(size=20); u2 /= np.linalg.norm(u2)
        v2 = rg.normal(size=20); v2 /= np.linalg.norm(v2)
        z2 = (A2 @ u2) * (B2 @ v2)
        # Pure strong IV (z2 -> A -> Y, zero direct z2 -> Y)
        At_iv = (rg.uniform(size=240) < expit(2.0 * z2)).astype(np.float64)
        Yt_iv = 2.0 * At_iv + rg.normal(size=240)
        p2 = [("mA", A2), ("mB", B2)]
        ra_iv = fit_strict_additive_loo_residual(p2, At_iv, is_binary=True)
        ry_iv = fit_strict_additive_loo_residual(p2, Yt_iv, is_binary=False)
        assert ra_iv is not None and ry_iv is not None
        if fit_crossfit_xmodal_bilinear_features(p2, [p2], [], use_r11_k5=True, joint_gate_pair=(ra_iv, ry_iv))[0].shape[1] > 0:
            iv_hits += 1
        # Unmeasured confounding null (U -> A, Y; X independent)
        U = rg.normal(size=240)
        At_u = (rg.uniform(size=240) < expit(1.5 * U)).astype(np.float64)
        Yt_u = 2.0 * U + rg.normal(size=240)
        ra_u = fit_strict_additive_loo_residual(p2, At_u, is_binary=True)
        ry_u = fit_strict_additive_loo_residual(p2, Yt_u, is_binary=False)
        assert ra_u is not None and ry_u is not None
        if fit_crossfit_xmodal_bilinear_features(p2, [p2], [], use_r11_k5=True, joint_gate_pair=(ra_u, ry_u))[0].shape[1] > 0:
            unm_hits += 1
    assert iv_hits <= 1, f"Pure strong IV falsely passed joint conjunction {iv_hits}/12 times"
    assert unm_hits <= 1, f"Unmeasured confounding null falsely passed joint conjunction {unm_hits}/12 times"


# ---------------------------------------------------------------------------
# 3. Non-F4 Breadth Guard: Collinear Dedup, Paired-Deviance e_null, & OAL Guard
# ---------------------------------------------------------------------------


def test_r11_breadth_guard_dedup_enull_and_oal_quadratic() -> None:
    rng = np.random.default_rng(11300)
    n = 240
    # A) Red-Bus / Blue-Bus collinear deduplication in _fit_simplex_weights
    x = rng.normal(size=n)
    p1 = expit(0.8 * x)
    p2 = expit(0.4 * x + 0.5 * rng.normal(size=n))
    y = (rng.uniform(size=n) < p1).astype(np.float64)
    P_uniq = np.column_stack([p1, p2])
    P_dup = np.column_stack([p1, p1.copy(), p2])
    w_uniq = _fit_simplex_weights(P_uniq, y, is_binary=True, dedup_collinear=True)
    w_dup = _fit_simplex_weights(P_dup, y, is_binary=True, dedup_collinear=True)
    assert abs(float(w_dup[0] + w_dup[1]) - float(w_uniq[0])) < 1e-10
    assert float(w_dup[1]) == 0.0
    assert abs(float(w_dup[2]) - float(w_uniq[1])) < 1e-10

    # B) Paired-deviance e_null gate: keeps e_null on pure RCT, drops e_null under confounding, exact swap symmetry!
    p_null = np.full(n, float(np.mean(y)), dtype=np.float64)
    P_conf = np.column_stack([p1, p2, p_null])
    w_conf = _fit_simplex_weights(P_conf, y, is_binary=True, dedup_collinear=True, null_col_idx=2)
    w_conf_sw = _fit_simplex_weights(1.0 - P_conf, 1.0 - y, is_binary=True, dedup_collinear=True, null_col_idx=2)
    assert float(w_conf[2]) == 0.0, f"Expected e_null gated off on confounded fold, got w={w_conf}"
    assert float(np.max(np.abs(w_conf - w_conf_sw))) < 1e-10

    y_rct = (rng.uniform(size=n) < 0.5).astype(np.float64)
    p_noise = expit(0.3 * rng.normal(size=n))
    p_null_r = np.full(n, float(np.mean(y_rct)), dtype=np.float64)
    w_rct = _fit_simplex_weights(np.column_stack([p_noise, p_null_r]), y_rct, is_binary=True, null_col_idx=1)
    assert float(w_rct[1]) > 0.5, f"Expected e_null active on pure RCT fold, got w={w_rct}"

    # C) Quadratic dropped-logit residual-confounding guard in feasibility.py
    d_raw = rng.normal(size=n)
    e_full = expit(1.2 * d_raw)
    e_drop = np.full(n, 0.5, dtype=np.float64)
    a_q = (rng.uniform(size=n) < 0.5).astype(np.int64)
    # Pure symmetric quadratic confounding in dropped logit (zero linear correlation!)
    r_quad = (d_raw**2 - float(np.mean(d_raw**2))) + 0.3 * rng.normal(size=n)
    z_lin_p, _ = _dropped_propensity_resid_coupling_z(e_full, e_drop, a_q, r_quad, r_quad, include_quadratic=False)
    z_quad_p, _ = _dropped_propensity_resid_coupling_z(e_full, e_drop, a_q, r_quad, r_quad, include_quadratic=True)
    z_quad_sw, _ = _dropped_propensity_resid_coupling_z(1.0 - e_full, 1.0 - e_drop, 1 - a_q, -2.0 * r_quad, -2.0 * r_quad, include_quadratic=True)
    assert z_quad_p > max(3.5, z_lin_p + 2.0), f"Quadratic guard failed to detect nonlinear dropped confounding: lin={z_lin_p:.2f}, quad={z_quad_p:.2f}"
    assert abs(z_quad_p - z_quad_sw) < 1e-10

    # D) OAL breadth guard exact 0.0 no-op on healthy ESS >= 0.45 overlap
    X_o = rng.normal(size=(n, 12))
    e_healthy = expit(0.5 * X_o[:, 0] - 0.4 * X_o[:, 1])
    a_h = (rng.uniform(size=n) < e_healthy).astype(np.int64)
    y_h = 1.0 * X_o[:, 0] + rng.normal(size=n)
    in_f = np.arange(n, dtype=np.int64) % 3
    e_va_in = expit(0.5 * X_o[:20, 0] - 0.4 * X_o[:20, 1])
    e_out, _, _, d_oal = fit_fold_local_oal_propensity_blend(
        X_tr=X_o,
        X_va=X_o[:20],
        a_tr_int=a_h,
        y_tr=y_h,
        e_in=e_healthy,
        e_va=e_va_in,
        alpha0_in=None,
        alpha1_in=None,
        alpha0_va=None,
        alpha1_va=None,
        mu0_in=np.zeros(n),
        mu1_in=np.zeros(n),
        in_folds=in_f,
        eta_clip=0.02,
        use_r11_ate_breadth_guard=True,
    )
    assert d_oal["active"] is False
    assert float(np.max(np.abs(e_out - e_va_in))) == 0.0

    # E) Asymptotic absolute-ESS OAL short-circuit: moderate overlap (ess_ratio ~ 0.45 < 0.65)
    #    with abundant absolute ESS >= 160 per arm short-circuits with exact 0.0 ULP no-op!
    n_big = 960
    X_big = rng.normal(size=(n_big, 12))
    e_mod = expit(1.5 * X_big[:, 0] - 1.2 * X_big[:, 1])
    a_big = (rng.uniform(size=n_big) < e_mod).astype(np.int64)
    y_big = 1.0 * X_big[:, 0] + rng.normal(size=n_big)
    e_va_big = expit(1.5 * X_big[:20, 0] - 1.2 * X_big[:20, 1])
    e_out_big, _, _, d_oal_big = fit_fold_local_oal_propensity_blend(
        X_tr=X_big,
        X_va=X_big[:20],
        a_tr_int=a_big,
        y_tr=y_big,
        e_in=e_mod,
        e_va=e_va_big,
        alpha0_in=None,
        alpha1_in=None,
        alpha0_va=None,
        alpha1_va=None,
        mu0_in=np.zeros(n_big),
        mu1_in=np.zeros(n_big),
        in_folds=np.arange(n_big, dtype=np.int64) % 4,
        eta_clip=0.02,
        use_r11_ate_breadth_guard=True,
    )
    assert d_oal_big["active"] is False
    assert float(np.max(np.abs(e_out_big - e_va_big))) == 0.0


# ---------------------------------------------------------------------------
# 4. R11-07: Adaptive Hierarchical Numeric-Note Pooling (Simultaneous Wins!)
# ---------------------------------------------------------------------------


def _run_numkm_case(case: str, seed: int = 0) -> tuple[float, float, float, int, int, int, int, float]:
    rng = np.random.default_rng(11400 + seed)
    n, n_tr, d_emb = 260, 190, 32
    idx_tr = np.arange(n_tr, dtype=np.int64)
    idx_va = np.arange(n_tr, n, dtype=np.int64)
    Q, _ = np.linalg.qr(rng.normal(size=(d_emb, 13)))
    cone = Q[:, 0]
    u = [Q[:, k] for k in range(1, 13)]

    def _unit(v: np.ndarray) -> np.ndarray:
        return v / max(float(np.linalg.norm(v)), 1e-12)

    phrase_map: dict[str, np.ndarray] = {}

    def _reg(name: str, base: np.ndarray, cos_t: float) -> None:
        nv = rng.normal(size=d_emb)
        nv -= float(nv @ base) * base
        nv -= float(nv @ cone) * cone
        sem = _unit(cos_t * _unit(base) + np.sqrt(max(1.0 - cos_t**2, 0.0)) * _unit(nv))
        phrase_map[name] = _unit(0.85 * cone + np.sqrt(1.0 - 0.85**2) * sem).astype(np.float32)

    hists: list[PatientHistory] = []
    if case == "single_unit_paraphrase":
        phrasings = [
            ["creatinine", "serum cr", "renal cr level", "scr value"],
            ["hemoglobin", "blood hgb", "hb level", "hgb reading"],
            ["lactate", "serum lac", "blood lactate", "lactic acid"],
        ]
        for b_i, plist in enumerate(phrasings):
            for ph in plist:
                _reg(ph, u[b_i], 0.63)
        Z = rng.normal(size=(n, 3))
        y = 1.6 * Z[:, 0] - 1.2 * Z[:, 1] + 0.9 * Z[:, 2] + 0.5 * rng.normal(size=n)
        for i in range(n):
            parts = [f"{plist[int(rng.integers(0, len(plist)))]} is {float(np.exp(0.5 + 0.45 * Z[i, b_i])):.2f} mg/dL" for b_i, plist in enumerate(phrasings)]
            hists.append(PatientHistory(notes=(PatientNote(-3.0, "progress", ". ".join(parts) + "."),)))
    elif case == "mixed_si_wave":
        for b_i, nm in enumerate(["hemoglobin", "tumor size", "glucose"]):
            _reg(nm, u[b_i], 0.96)
        zh, zt, zg = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
        y = 1.4 * np.sin(1.3 * zh) + 1.3 * np.maximum(0.0, zt) - 0.65 * (zg**2 - 1.0) + 0.5 * rng.normal(size=n)
        for i in range(n):
            u_h = "g/L" if rng.uniform() < 0.45 else "g/dL"
            v_h = float(np.exp(2.5 + 0.25 * zh[i]) * (10.0 if u_h == "g/L" else 1.0))
            u_t = "mm" if rng.uniform() < 0.45 else "cm"
            v_t = float(np.exp(1.2 + 0.45 * zt[i]) * (10.0 if u_t == "mm" else 1.0))
            u_g = "mmol/L" if rng.uniform() < 0.45 else "mg/dL"
            v_g = float(np.exp(4.8 + 0.35 * zg[i]) / (18.0 if u_g == "mmol/L" else 1.0))
            hists.append(PatientHistory(notes=(PatientNote(-3.0, "progress", f"hemoglobin is {v_h:.2f} {u_h}. tumor size is {v_t:.2f} {u_t}. glucose is {v_g:.2f} {u_g}."),)))
    elif case == "small_vocab_ngL":
        phrasings = ["troponin", "serum trop", "cardiac trop"]
        for ph in phrasings:
            _reg(ph, u[0], 0.66)
        v1 = np.clip(10.0 + 4.0 * rng.normal(size=n), 1.0, 40.0)
        v2 = np.clip(v1 + 6.0 * rng.normal(size=n), 1.0, 60.0)
        y = 0.5 * (v2 - v1) + 0.15 * v2 + 0.6 * rng.normal(size=n)
        for i in range(n):
            p1 = phrasings[int(rng.integers(0, 3))]
            p2 = phrasings[int(rng.integers(0, 3))]
            hists.append(PatientHistory(notes=(PatientNote(-7.0, "progress", f"{p1} is {v1[i]:.2f} ng/L."), PatientNote(-1.0, "progress", f"{p2} is {v2[i]:.2f} ng/L."))))
    else:
        raise ValueError(case)

    def _embed_fn(ctx_list):
        out = []
        for s in ctx_list:
            sl = str(s).lower()
            hit = next((v for k, v in phrase_map.items() if k in sl), None)
            if hit is None:
                h_v = np.random.default_rng(abs(hash(sl)) % (2**31)).normal(size=d_emb)
                hit = _unit(h_v).astype(np.float32)
            out.append(hit)
        return out

    rmses, ks, ps = {}, {}, {}
    spec_diff: float | None = None
    for mode, r10_e, r10_k, r11_k in [
        ("R9", False, False, False),
        ("R10", True, True, False),
        ("R11", True, True, True),
    ]:
        enc = NeuralNumericMentionEncoder(
            encode_fn=_embed_fn, encode_fn_id=f"t11_{case}_{seed}_{mode}",
            use_global_cache=False, use_paraphrase_numkm=True,
            use_copy_forward_dedup=True, use_r10_scale_aware_numkm=r10_e,
        )
        cm = enc.encode_histories_split(tuple(hists))
        res = fit_transform_fold_num_km(
            cm, cm, idx_tr, idx_va, max_clusters=24, sim_threshold=0.70,
            enable_anisotropy_centering=True, use_paraphrase_numkm=True,
            use_copy_forward_dedup=True, use_r10_scale_aware_numkm=r10_k,
            use_r11_hier_numkm=r11_k, return_model=(mode == "R11"),
        )
        if mode == "R11":
            # ASTRA11-M2-P1-05: explicitly require fitted_model for active cases and verify exact 0.0
            # replay, singleton query independence, and held-out zero/negative numeric perturbation invariance.
            assert res.n_clusters_kept >= 1 and res.Z_va.size > 0
            assert res.fitted_model is not None, f"Expected fitted_model for active R11 case={case}"
            z_sp, _, _, _ = res.fitted_model.transform(cm, cm.n_patients)
            spec_diff = float(np.max(np.abs(z_sp[idx_va] - res.Z_va)))
            assert spec_diff == 0.0
            cm_1q = cm.subset_patients(np.array([int(idx_va[0])], dtype=np.int64))
            res_1q = fit_transform_fold_num_km(
                cm, cm_1q, idx_tr, idx_va, max_clusters=24, sim_threshold=0.70,
                enable_anisotropy_centering=True, use_paraphrase_numkm=True,
                use_copy_forward_dedup=True, use_r10_scale_aware_numkm=r10_k,
                use_r11_hier_numkm=r11_k, return_model=True,
            )
            assert res_1q.fitted_model is not None
            assert float(np.max(np.abs(res_1q.Z_tr - res.Z_tr))) == 0.0
            assert float(np.max(np.abs(res_1q.Z_q - res.Z_q[idx_va[:1]]))) == 0.0
            z_sp_1q, _, _, _ = res_1q.fitted_model.transform(cm_1q, cm_1q.n_patients)
            assert float(np.max(np.abs(z_sp_1q - res_1q.Z_q))) == 0.0
            # Held-out zero & negative numeric value perturbation must have exact 0.0 effect on Z_tr
            # and produce zero nonfinite transformed outputs.
            import re as _re

            va_set = set(int(i) for i in idx_va)
            hists_pert = []
            for pi, ph in enumerate(hists):
                if pi not in va_set:
                    hists_pert.append(ph)
                else:
                    repl = "0.0" if (pi % 2 == 0) else "-5.0"
                    new_notes = tuple(
                        PatientNote(
                            nt.day,
                            nt.note_type,
                            _re.sub(r"-?\d+(?:\.\d+)?", repl, nt.text),
                        )
                        for nt in ph.notes
                    )
                    hists_pert.append(PatientHistory(notes=new_notes, labs=ph.labs))
            cm_pert = enc.encode_histories_split(tuple(hists_pert))
            res_pert = fit_transform_fold_num_km(
                cm_pert, cm_pert, idx_tr, idx_va, max_clusters=24, sim_threshold=0.70,
                enable_anisotropy_centering=True, use_paraphrase_numkm=True,
                use_copy_forward_dedup=True, use_r10_scale_aware_numkm=r10_k,
                use_r11_hier_numkm=r11_k, return_model=True,
            )
            assert res_pert.fitted_model is not None
            assert float(np.max(np.abs(res_pert.Z_tr - res.Z_tr))) == 0.0
            assert np.all(np.isfinite(res_pert.Z_va)) and np.all(np.isfinite(res_pert.Z_q))
            z_sp_pert, _, _, _ = res_pert.fitted_model.transform(cm_pert, cm_pert.n_patients)
            assert np.all(np.isfinite(z_sp_pert))
            assert float(np.max(np.abs(z_sp_pert[idx_va] - res_pert.Z_va))) == 0.0
        if res.Z_tr.shape[1] == 0:
            rmse = float(np.sqrt(np.mean((y[idx_va] - np.mean(y[idx_tr])) ** 2)))
        else:
            pred = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(res.Z_tr, y[idx_tr]).predict(res.Z_va)
            rmse = float(np.sqrt(np.mean((y[idx_va] - pred) ** 2)))
        rmses[mode], ks[mode], ps[mode] = rmse, res.n_clusters_kept, res.Z_tr.shape[1]
    assert spec_diff is not None
    return rmses["R9"], rmses["R10"], rmses["R11"], ks["R10"], ks["R11"], ps["R10"], ps["R11"], spec_diff


def test_r11_07_adaptive_hierarchical_numeric_note_pooling() -> None:
    # 1. Single-unit paraphrased (pco=0): R11 beats BOTH R10 & R9 while eliminating R10's cluster shatter!
    r9_su, r10_su, r11_su, k10_su, k11_su, p10_su, p11_su, sd_su = _run_numkm_case("single_unit_paraphrase", seed=0)
    assert sd_su == 0.0
    assert k11_su <= 5 and k10_su >= 6 and k11_su < k10_su, f"Expected R11 consolidation vs R10 shatter: K11={k11_su}, K10={k10_su}"
    assert p11_su <= int(0.60 * p10_su), f"Expected compact R11 features: p11={p11_su} vs p10={p10_su}"
    assert r11_su < 0.90 * r10_su and r11_su < 0.80 * r9_su, f"R11={r11_su:.4f} R10={r10_su:.4f} R9={r9_su:.4f}"

    # 2. Mixed-SI multi-analyte wave: R11 preserves R10 dominance & crushes R9!
    r9_si, r10_si, r11_si, _, _, _, _, sd_si = _run_numkm_case("mixed_si_wave", seed=0)
    assert sd_si == 0.0
    assert r11_si <= 1.03 * r10_si and r11_si < 0.65 * r9_si, f"Mixed-SI R11={r11_si:.4f} R10={r10_si:.4f} R9={r9_si:.4f}"

    # 3. Sub-micromolar small-vocab ng/L: R11 fixes R10's K=0 collapse completely!
    _, r10_ng, r11_ng, k10_ng, k11_ng, _, _, sd_ng = _run_numkm_case("small_vocab_ngL", seed=0)
    assert sd_ng == 0.0
    assert k10_ng == 0 and k11_ng >= 1, f"Expected R10 K=0 bug fixed by R11: K10={k10_ng}, K11={k11_ng}"
    assert r11_ng < 0.35 * r10_ng, f"Expected huge ng/L recovery: R11={r11_ng:.4f} vs R10={r10_ng:.4f}"


# ---------------------------------------------------------------------------
# 5. End-to-End Contract, Invariances, Persistence, & F4 Binary RIC Test
# ---------------------------------------------------------------------------


def test_r11_unified_end_to_end_contract_invariances_and_persistence() -> None:
    rng = np.random.default_rng(11500)
    n_ctx, n_q = 180, 10
    n = n_ctx + n_q
    X = rng.normal(size=(n, 10))
    A = (rng.uniform(size=n_ctx) < expit(0.5 * X[:n_ctx, 0] - 0.4 * X[:n_ctx, 1])).astype(np.int8)
    Y_c = 1.0 + 0.9 * X[:n_ctx, 0] - 0.7 * X[:n_ctx, 1] + A * (0.6 + 0.4 * X[:n_ctx, 2]) + 0.6 * rng.normal(size=n_ctx)
    hists = tuple(
        PatientHistory(
            notes=(
                PatientNote(-7.0, "progress", f"Baseline hemoglobin is {12.5 + 1.2 * X[i, 0]:.1f} g/dL."),
                PatientNote(-2.0, "progress", f"Followup serum cr is {1.1 + 0.2 * abs(X[i, 1]):.2f} mg/dL."),
            ),
            labs={"lab_a": ((-4.0, float(10.0 + X[i, 2])),)},
        )
        for i in range(n)
    )
    st_c = FactualStudy(
        "r11_contract_cont", "continuous", "multimodal", A, Y_c, n_q,
        X[:n_ctx], X[n_ctx:], histories_ctx=hists[:n_ctx], histories_q=hists[n_ctx:],
    )
    fast_kw = dict(n_folds=3, n_fold_jobs=3, use_neural_text=False, use_neural_numeric=False, neural_device="cpu", cf_trees=32)
    est = UnifiedCausalPipelineV35.round11_unified(**fast_kw)

    p_c = est.fit_predict(st_c, seed=0)
    p_c.validate(n_q, "continuous")
    dig_c = p_c.digest(st_c.study_id, "round11_unified", version="v3", strict=True)
    assert len(dig_c) == 64

    # 1) Exact 0.0 query-batch independence
    st_1q = FactualStudy(
        st_c.study_id, "continuous", "multimodal", A, Y_c, 1,
        X[:n_ctx], X[n_ctx : n_ctx + 1], histories_ctx=hists[:n_ctx], histories_q=hists[n_ctx : n_ctx + 1],
    )
    p_1q = est.fit_predict(st_1q, seed=0)
    assert float(np.max(np.abs(p_1q.mu0 - p_c.mu0[:1]))) == 0.0
    assert float(np.max(np.abs(p_1q.mu1 - p_c.mu1[:1]))) == 0.0
    assert float(np.max(np.abs(p_1q.cate - p_c.cate[:1]))) == 0.0

    # 2) Treatment-swap A <-> 1 - A equivariance
    st_sw = FactualStudy(
        st_c.study_id, "continuous", "multimodal", (1 - A).astype(np.int8), Y_c, n_q,
        X[:n_ctx], X[n_ctx:], histories_ctx=hists[:n_ctx], histories_q=hists[n_ctx:],
    )
    p_sw = est.fit_predict(st_sw, seed=0)
    assert abs(float(p_sw.ate) + float(p_c.ate)) < 1e-4
    assert float(np.max(np.abs(p_sw.cate + p_c.cate))) < 2e-3

    # 3) Signed continuous affine equivariance (c = -2.5 < 0, b = +7.0)
    st_aff = FactualStudy(
        st_c.study_id, "continuous", "multimodal", A, -2.5 * Y_c + 7.0, n_q,
        X[:n_ctx], X[n_ctx:], histories_ctx=hists[:n_ctx], histories_q=hists[n_ctx:],
    )
    p_aff = est.fit_predict(st_aff, seed=0)
    assert abs(float(p_aff.ate) - (-2.5 * float(p_c.ate))) < 5e-3
    assert float(np.max(np.abs(p_aff.cate - (-2.5 * p_c.cate)))) < 1e-2

    # 4) Column-permutation & note-order invariance
    perm_c = rng.permutation(10)
    hists_rev = tuple(PatientHistory(notes=tuple(reversed(h.notes)), labs=h.labs) for h in hists)
    st_perm = FactualStudy(
        st_c.study_id, "continuous", "multimodal", A, Y_c, n_q,
        X[:n_ctx][:, perm_c], X[n_ctx:][:, perm_c], histories_ctx=hists_rev[:n_ctx], histories_q=hists_rev[n_ctx:],
    )
    p_perm = est.fit_predict(st_perm, seed=0)
    assert abs(float(p_perm.ate) - float(p_c.ate)) / max(float(np.std(Y_c)), 1e-8) < 2e-3
    assert float(np.max(np.abs(p_perm.cate - p_c.cate))) < 0.12

    # 5) .fit() -> .predict() (<= 1e-7 vs fit_predict, matching test_r10_fit_predict_api) & .save() -> .load() -> .predict() 0.0 ULP parity!
    q_coh = QueryCohort(X_manual=X[n_ctx:], histories=hists[n_ctx:])
    fitted = UnifiedCausalPipelineV35.round11_unified(**fast_kw).fit(st_c, seed=0)
    p_mem = fitted.predict(q_coh)
    assert float(np.max(np.abs(p_mem.mu0 - p_c.mu0))) < 1e-7
    assert float(np.max(np.abs(p_mem.mu1 - p_c.mu1))) < 1e-7
    assert float(np.max(np.abs(p_mem.cate - p_c.cate))) < 1e-7
    with tempfile.TemporaryDirectory() as td:
        save_dir = Path(td) / "r11_cont_model"
        fitted.save(save_dir)
        loaded = UnifiedCausalPipelineV35.load(save_dir)
        assert loaded.use_r11_xmodal_k5_riesz is True
        assert loaded.use_r11_ate_breadth_guard is True
        assert loaded.use_r11_hier_numkm is True
        p_disk = loaded.predict(q_coh)
        assert float(np.max(np.abs(p_disk.mu0 - p_mem.mu0))) == 0.0
        assert float(np.max(np.abs(p_disk.mu1 - p_mem.mu1))) == 0.0
        assert float(np.max(np.abs(p_disk.cate - p_mem.cate))) == 0.0

    # 6) RMST horizon-scale equivariance & strict v3 digest
    H = 100.0
    lam = 0.012 * np.exp(0.35 * X[:n_ctx, 0] - 0.35 * X[:n_ctx, 1] - 0.4 * A)
    t_ev = rng.exponential(1.0 / lam)
    t_ce = rng.exponential(1.0 / 0.004, size=n_ctx)
    t_obs = np.minimum(t_ev, t_ce)
    ev = (t_ev <= t_ce).astype(np.int8)
    st_r1 = FactualStudy(
        "r11_rmst_1", "rmst", "tabular_only", A, np.minimum(t_obs, H), n_q,
        X[:n_ctx], X[n_ctx:], event_time_ctx=t_obs, event_indicator_ctx=ev, rmst_horizon=H,
    )
    st_r3 = FactualStudy(
        "r11_rmst_3", "rmst", "tabular_only", A, np.minimum(3.0 * t_obs, 3.0 * H), n_q,
        X[:n_ctx], X[n_ctx:], event_time_ctx=3.0 * t_obs, event_indicator_ctx=ev, rmst_horizon=3.0 * H,
    )
    p_r1 = est.fit_predict(st_r1, seed=0)
    p_r3 = est.fit_predict(st_r3, seed=0)
    p_r1.validate(n_q, "rmst")
    assert len(p_r1.digest(st_r1.study_id, "round11_unified", version="v3", strict=True)) == 64
    assert abs(float(p_r3.ate) - 3.0 * float(p_r1.ate)) < 1e-2


def test_r11_04_end_to_end_binary_f4_multimodal_ric() -> None:
    rng = np.random.default_rng(11600)
    n_ctx, n_q = 360, 10
    n = n_ctx + n_q
    topic_vocab = [
        ("cardiac rhythm sinus stable", "cardiac rhythm ectopic flutter"),
        ("pulmonary fields clear bilateral", "pulmonary fields coarse bibasilar"),
        ("renal filtration intact baseline", "renal filtration reduced chronic"),
        ("hepatic enzymes normal range", "hepatic enzymes elevated mild"),
        ("endocrine glycemic control steady", "endocrine glycemic variability high"),
        ("hematologic counts preserved normal", "hematologic counts mild anemia"),
        ("neurologic exam fully alert", "neurologic exam mild somnolence"),
        ("vascular perfusion warm distal", "vascular perfusion cool peripheral"),
        ("genomic marker alpha positive", "genomic marker alpha negative"),
        ("follow up interval routine", "follow up interval shortened"),
    ]
    topics = rng.choice([-1.0, 1.0], size=(n, 10))
    labs_z = rng.normal(size=(n, 10))
    X_man = rng.normal(size=(n, 6))
    inter = topics[:, 8] * labs_z[:, 0]
    A = (rng.uniform(size=n) < expit(1.6 * inter)).astype(np.int8)
    Y = (rng.uniform(size=n_ctx) < expit(2.0 * inter[:n_ctx])).astype(np.float64)
    hists = []
    for i in range(n):
        clauses = []
        for t_j in range(8):
            ph = topic_vocab[t_j][0] if topics[i, t_j] > 0 else topic_vocab[t_j][1]
            clauses.extend([ph] * (3 if t_j < 4 else 2))
        clauses.append(topic_vocab[8][0] if topics[i, 8] > 0 else topic_vocab[8][1])
        clauses.append(topic_vocab[9][0] if topics[i, 9] > 0 else topic_vocab[9][1])
        labs_d = {f"lab_{j}": ((-5.0, float(10.0 + 2.0 * labs_z[i, j])),) for j in range(10)}
        hists.append(PatientHistory(notes=(PatientNote(-4.0, "progress", ". ".join(clauses) + "."),), labs=labs_d))
    st = FactualStudy(
        "r11_e2e_f4_bin", "binary", "multimodal", A[:n_ctx], Y, n_q,
        X_man[:n_ctx], X_man[n_ctx:], histories_ctx=tuple(hists[:n_ctx]), histories_q=tuple(hists[n_ctx:]),
        manual_feature_names=tuple(f"m{j}" for j in range(6)),
    )
    fast_kw = dict(n_folds=3, n_fold_jobs=3, use_neural_text=False, use_neural_numeric=False, neural_device="cpu", cf_trees=40)
    pred = UnifiedCausalPipelineV35.round11_unified(**fast_kw).fit_predict(st, seed=0)
    pred.validate(n_q, "binary")
    assert len(pred.digest(st.study_id, "round11_unified", version="v3", strict=True)) == 64
    e_oof = np.asarray(pred.extra["_oof_audit_arrays"]["e_oof"], dtype=np.float64)
    auroc = _auroc_binary(st.A_ctx, e_oof)
    assert auroc >= 0.75, f"Expected R11 binary F4 AUROC >= 0.75, got {auroc:.3f}"
    assert abs(float(pred.ate)) < max(0.09, 2.5 * float(pred.ate_se)), (
        f"Expected near-zero R11 binary F4 ATE, got {pred.ate:.4f} (SE={pred.ate_se:.4f})"
    )


def test_r11_dr_rmst_ipcw_gam_wave_and_invariances() -> None:
    """Verify Robins-Rotnitzky DR-RMST _fit_ipcw_gam recovers censored nonlinear waves with exact invariances."""
    from oci.swarm_pipeline.unified_v3 import _BlockBundle, _ExactTimeRMSTArmModel

    rng = np.random.default_rng(11700)
    n_tr, n_va = 420, 200
    n = n_tr + n_va
    X = rng.normal(size=(n, 10))
    # Strongly oscillatory nonlinear hazard (hard for linear Cox/PH, ideal for 1D RKHS DR-RMST)
    f_wave = 1.15 * np.sin(2.4 * X[:, 0]) + 0.95 * np.cos(2.0 * X[:, 1])
    lam_ev = 1.1 * np.exp(f_wave)
    true_rmst = (1.0 - np.exp(-lam_ev)) / np.maximum(lam_ev, 1e-8)
    t_ev = rng.exponential(1.0 / lam_ev)
    # ~45% independent + covariate-dependent censoring
    lam_ce = 0.85 * np.exp(0.35 * X[:, 2])
    t_ce = rng.exponential(1.0 / lam_ce)
    t_obs = np.minimum(t_ev, t_ce)
    ev = (t_ev <= t_ce).astype(np.int8)

    bf_tr = _BlockBundle(
        blocks={"manual": X[:n_tr]},
        feature_names={"manual": [f"x{j}" for j in range(10)]},
        block_order=("manual",),
    )
    bf_va = _BlockBundle(
        blocks={"manual": X[n_tr:]},
        feature_names={"manual": [f"x{j}" for j in range(10)]},
        block_order=("manual",),
    )
    loc_f = np.arange(n_tr, dtype=np.int64) % 4
    m_r10 = _ExactTimeRMSTArmModel(
        seed=0,
        v34_exact_rmst=True,
        v35_enhanced=True,
        use_r9_nonlinear_screen=True,
        use_r10_xmodal_bilin=True,
        use_r11_xmodal_k5_riesz=False,
    ).fit(bf_tr, np.minimum(t_obs[:n_tr], 1.0), ev[:n_tr], loc_f)
    m_r11 = _ExactTimeRMSTArmModel(
        seed=0,
        v34_exact_rmst=True,
        v35_enhanced=True,
        use_r9_nonlinear_screen=True,
        use_r10_xmodal_bilin=True,
        use_r11_xmodal_k5_riesz=True,
    ).fit(bf_tr, np.minimum(t_obs[:n_tr], 1.0), ev[:n_tr], loc_f)

    assert m_r11.ipcw_gam is not None and 0.05 <= m_r11.ipcw_gam_w <= 1.0, (
        f"Expected DR-RMST ipcw_gam active in [0.05, 1.0], got w={m_r11.ipcw_gam_w}"
    )
    assert "_oof_s_grid" not in m_r11.ev_bundle and "_oof_s_grid" not in m_r11.ce_bundle
    mu_r10, _, _ = m_r10.predict_mu_and_pseudo(bf_va)
    mu_r11, _, _ = m_r11.predict_mu_and_pseudo(bf_va)
    rmse_r10 = float(np.sqrt(np.mean((mu_r10 - true_rmst[n_tr:]) ** 2)))
    rmse_r11 = float(np.sqrt(np.mean((mu_r11 - true_rmst[n_tr:]) ** 2)))
    assert rmse_r11 < 0.90 * rmse_r10, f"Expected DR-RMST to cut wave RMSE >=10%: r10={rmse_r10:.4f}, r11={rmse_r11:.4f}"

    # Verify exact .save()/.load()/.predict() 0.0 ULP parity & horizon-scale equivariance end-to-end on RMST
    A = (rng.uniform(size=n_tr) < expit(0.4 * X[:n_tr, 2])).astype(np.int8)
    H1, H2 = 100.0, 365.0
    st1 = FactualStudy(
        "r11_dr_rmst_h1", "rmst", "tabular_only", A, np.minimum(H1 * t_obs[:n_tr], H1), n_va,
        X[:n_tr], X[n_tr:], event_time_ctx=H1 * t_obs[:n_tr], event_indicator_ctx=ev[:n_tr], rmst_horizon=H1,
    )
    st2 = FactualStudy(
        "r11_dr_rmst_h2", "rmst", "tabular_only", A, np.minimum(H2 * t_obs[:n_tr], H2), n_va,
        X[:n_tr], X[n_tr:], event_time_ctx=H2 * t_obs[:n_tr], event_indicator_ctx=ev[:n_tr], rmst_horizon=H2,
    )
    fast_kw = dict(n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False, neural_device="cpu", cf_trees=24)
    fit1 = UnifiedCausalPipelineV35.round11_unified(**fast_kw).fit(st1, seed=0)
    fit2 = UnifiedCausalPipelineV35.round11_unified(**fast_kw).fit(st2, seed=0)
    q_c = QueryCohort(X_manual=X[n_tr:])
    p1 = fit1.predict(q_c)
    p2 = fit2.predict(q_c)
    assert float(np.max(np.abs(p2.mu0 - (H2 / H1) * p1.mu0))) < 1e-6
    assert float(np.max(np.abs(p2.mu1 - (H2 / H1) * p1.mu1))) < 1e-6
    with tempfile.TemporaryDirectory() as td:
        sd = Path(td) / "r11_rmst_model"
        fit1.save(sd)
        p1_disk = UnifiedCausalPipelineV35.load(sd).predict(q_c)
        assert float(np.max(np.abs(p1_disk.mu0 - p1.mu0))) == 0.0
        assert float(np.max(np.abs(p1_disk.mu1 - p1.mu1))) == 0.0


def test_r11_astra_m2_p0_01_bilinear_pass2_strict_fold_isolation() -> None:
    """ASTRA11-M2-P0-01: Pass-1 & Pass-2 held-out bilinear features must have exact 0.0 target feedback."""
    rng = np.random.default_rng(719)
    n_tr, n_q = 480, 9
    A = rng.normal(size=(n_tr + n_q, 4))
    B = rng.normal(size=(n_tr + n_q, 4))
    t = 3.0 * A[:n_tr, 0] * B[:n_tr, 0] + 1.4 * A[:n_tr, 1] * B[:n_tr, 1] + 0.1 * rng.normal(size=n_tr)

    pools_tr = [("a", A[:n_tr]), ("b", B[:n_tr])]
    pools_ev = [[("a", A[n_tr:]), ("b", B[n_tr:])]]
    perm = np.random.default_rng(np.random.SeedSequence([20261001, n_tr])).permutation(n_tr)
    fold0 = np.sort(perm[0::5])

    z_orig, z_ev_orig, _, _, d_orig = fit_crossfit_xmodal_bilinear_features(
        pools_tr, pools_ev, [t], use_r11_k5=True, max_out_features=4, include_rbf=True, include_sparse=False,
    )
    assert d_orig["n_passed"] >= 2 and z_orig.shape[1] >= 2

    # 1) Exact Astra target-swap perturbation on first two held-out rows of fold 0.
    t_swap = t.copy()
    t_swap[fold0[0]], t_swap[fold0[1]] = t_swap[fold0[1]], t_swap[fold0[0]]
    z_swap, _, _, _, d_swap = fit_crossfit_xmodal_bilinear_features(
        pools_tr, pools_ev, [t_swap], use_r11_k5=True, max_out_features=4, include_rbf=True, include_sparse=False,
    )
    assert d_swap["n_passed"] == d_orig["n_passed"]
    for col_j in range(z_orig.shape[1]):
        assert float(np.max(np.abs(z_swap[fold0, col_j] - z_orig[fold0, col_j]))) == 0.0

    # 2) Non-mean-preserving perturbation on fold 0: every Pass-1 & Pass-2 held-out feature must be 0.0 unchanged
    #    (modulo global canonical sign +/-1).
    t_shift = t.copy()
    t_shift[fold0[:5]] += 4.5
    z_shift, _, _, _, d_shift = fit_crossfit_xmodal_bilinear_features(
        pools_tr, pools_ev, [t_shift], use_r11_k5=True, max_out_features=4, include_rbf=True, include_sparse=False,
    )
    assert d_shift["n_passed"] == d_orig["n_passed"]
    for col_j in range(z_orig.shape[1]):
        d_same = float(np.max(np.abs(z_shift[fold0, col_j] - z_orig[fold0, col_j])))
        d_flip = float(np.max(np.abs(z_shift[fold0, col_j] + z_orig[fold0, col_j])))
        assert min(d_same, d_flip) == 0.0

    # 3) Exact O(d_a) x O(d_b) rotational invariance preserved under nested Pass-2 deflation.
    Qa, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    Qb, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    z_rot, z_ev_rot, _, _, d_rot = fit_crossfit_xmodal_bilinear_features(
        [("a", A[:n_tr] @ Qa), ("b", B[:n_tr] @ Qb)],
        [[("a", A[n_tr:] @ Qa), ("b", B[n_tr:] @ Qb)]],
        [t],
        use_r11_k5=True, max_out_features=4, include_rbf=True, include_sparse=False,
    )
    assert d_rot["n_passed"] == d_orig["n_passed"]
    assert float(np.max(np.abs(np.abs(z_rot) - np.abs(z_orig)))) < 1e-10
    assert float(np.max(np.abs(np.abs(z_ev_rot[0]) - np.abs(z_ev_orig[0])))) < 1e-10

    # 4) Fold-local conjunctive joint_gate_pair isolation under fold-0 perturbation.
    z_c1, _, _, _, d_c1 = fit_crossfit_xmodal_bilinear_features(
        pools_tr, pools_ev, [], use_r11_k5=True, max_out_features=4,
        include_rbf=False, include_sparse=False,
        joint_gate_pair=(
            (A[:n_tr, 0] * B[:n_tr, 0] + 0.5 * rng.normal(size=n_tr) > 0.0).astype(np.float64),
            t,
        ),
    )
    assert d_c1["n_passed"] >= 1
    ga_base = (A[:n_tr, 0] * B[:n_tr, 0] + 0.5 * np.random.default_rng(720).normal(size=n_tr) > 0.0).astype(np.float64)
    z_ca, _, _, _, d_ca = fit_crossfit_xmodal_bilinear_features(
        pools_tr, pools_ev, [], use_r11_k5=True, max_out_features=4,
        include_rbf=False, include_sparse=False, joint_gate_pair=(ga_base, t),
    )
    ga_pert = ga_base.copy()
    ga_pert[fold0[:6]] = 1.0 - ga_pert[fold0[:6]]
    t_cpert = t.copy()
    t_cpert[fold0[:6]] += 3.0
    z_cb, _, _, _, d_cb = fit_crossfit_xmodal_bilinear_features(
        pools_tr, pools_ev, [], use_r11_k5=True, max_out_features=4,
        include_rbf=False, include_sparse=False, joint_gate_pair=(ga_pert, t_cpert),
    )
    assert d_ca["n_passed"] >= 1 and d_cb["n_passed"] == d_ca["n_passed"]
    for col_j in range(z_ca.shape[1]):
        d_same = float(np.max(np.abs(z_cb[fold0, col_j] - z_ca[fold0, col_j])))
        d_flip = float(np.max(np.abs(z_cb[fold0, col_j] + z_ca[fold0, col_j])))
        assert min(d_same, d_flip) == 0.0


def test_r11_astra_m2_p0_02_dr_rmst_gam_strict_nested_isolation() -> None:
    """ASTRA11-M2-P0-02: DR-RMST GAM training pseudo-outcomes & held-out predictions must have 0.0 fold-0 leakage."""
    import sys
    from oci.swarm_pipeline.unified_v3 import _BlockBundle, _ExactTimeRMSTArmModel

    rng = np.random.default_rng(11700)
    n_tot, n_tr, d = 620, 420, 10
    X = rng.normal(size=(n_tot, d))
    f_wave = 1.15 * np.sin(2.4 * X[:, 0]) + 0.95 * np.cos(2.0 * X[:, 1])
    lam_ev = 1.1 * np.exp(f_wave)
    t_ev = rng.exponential(1.0 / lam_ev)
    lam_ce = 0.85 * np.exp(0.35 * X[:, 2])
    t_ce = rng.exponential(1.0 / lam_ce)
    t_obs = np.minimum(np.minimum(t_ev, t_ce), 1.0)
    ev_obs = ((t_ev <= t_ce) & (t_ev < 1.0)).astype(np.int8)

    t_tr = t_obs[:n_tr].copy()
    ev_tr = ev_obs[:n_tr].copy()
    bf_tr = _BlockBundle(
        blocks={"manual": X[:n_tr]},
        feature_names={"manual": [f"x{j}" for j in range(d)]},
        block_order=("manual",),
    )
    loc_folds = np.arange(n_tr, dtype=np.int64) % 4

    def _fit_and_capture(t_vec: np.ndarray, ev_vec: np.ndarray) -> tuple[_ExactTimeRMSTArmModel, dict[str, object]]:
        captured: dict[str, object] = {}

        def _tracer(frame, event, arg):
            if event == "return" and frame.f_code.co_name == "_fit_ipcw_gam":
                loc = frame.f_locals
                if "cv_arr" in loc and "oof_gam_dr" in loc and "y_dr_tr_by_fold" in loc:
                    captured["cv_arr"] = loc["cv_arr"].copy()
                    captured["m_eval"] = loc["m_eval"].copy() if "m_eval" in loc else None
                    captured["ms_dr_oof"] = loc["ms_dr_oof"].copy()
                    captured["y_dr_tr_0"] = loc["y_dr_tr_by_fold"][0].copy()
                    captured["oof_gam_dr"] = {k: v.copy() for k, v in loc["oof_gam_dr"].items()}
            return _tracer

        m = _ExactTimeRMSTArmModel(
            eta_g=0.05,
            max_times=128,
            seed=11,
            v34_exact_rmst=True,
            v35_enhanced=True,
            use_r9_nonlinear_screen=True,
            use_r10_xmodal_bilin=True,
            use_r11_xmodal_k5_riesz=True,
        )
        prev = sys.gettrace()
        sys.settrace(_tracer)
        try:
            m.fit(bf_tr, t_vec, ev_vec, loc_folds)
        finally:
            sys.settrace(prev)
        return m, captured

    m_orig, cap_orig = _fit_and_capture(t_tr, ev_tr)
    assert m_orig.ipcw_gam is not None and m_orig.ipcw_gam_w > 0.05
    cv_arr = cap_orig["cv_arr"]
    assert isinstance(cv_arr, np.ndarray)

    # Exact Astra perturbation: within each event-status group, move eligible fold-0 times
    # 85% toward their next ordered time, preserving event status and ordering.
    t_pert = t_tr.copy()
    n_changed = 0
    for ev_val in (0, 1):
        g_idx = np.where((ev_tr == ev_val) & (t_tr < 1.0 - 1e-12))[0]
        g_ord = g_idx[np.argsort(t_tr[g_idx], kind="mergesort")]
        for pos in range(len(g_ord) - 1):
            ri = int(g_ord[pos])
            rj = int(g_ord[pos + 1])
            if int(cv_arr[ri]) == 0 and (t_tr[rj] - t_tr[ri]) > 1e-9:
                t_pert[ri] = t_tr[ri] + 0.85 * (t_tr[rj] - t_tr[ri])
                n_changed += 1
    assert n_changed >= 30

    m_pert, cap_pert = _fit_and_capture(t_pert, ev_tr)
    assert m_pert.ipcw_gam is not None and m_pert.ipcw_gam_w > 0.05
    assert int(np.sum(cap_pert["cv_arr"] != cv_arr)) == 0
    assert cap_orig["m_eval"] is not None and cap_pert["m_eval"] is not None
    assert int(np.sum(cap_pert["m_eval"] != cap_orig["m_eval"])) == 0
    assert float(np.max(np.abs(cap_pert["y_dr_tr_0"] - cap_orig["y_dr_tr_0"]))) == 0.0
    f0_mask = cv_arr == 0
    assert float(np.max(np.abs(cap_pert["ms_dr_oof"][f0_mask] - cap_orig["ms_dr_oof"][f0_mask]))) == 0.0
    for c_nm in cap_orig["oof_gam_dr"]:
        diff_g = float(np.max(np.abs(cap_pert["oof_gam_dr"][c_nm][f0_mask] - cap_orig["oof_gam_dr"][c_nm][f0_mask])))
        assert diff_g == 0.0, f"Leakage in held-out GAM candidate {c_nm}: {diff_g}"


def test_r11_astra_m2_c2_p0_01_production_arm_caller_and_residuals() -> None:
    """ASTRA11-M2-C2-P0-01: Production _fit_arm_outcome_models_set (plus propensity & pooled) exact 0.0 isolation."""
    import sys
    from oci.swarm_pipeline.unified_v3 import (
        _BlockBundle,
        _fit_arm_outcome_models_set,
        _fit_pooled_s_outcome_candidates,
        _fit_propensity_models_set,
    )

    rng = np.random.default_rng(719)
    n_tr, n_ev = 480, 9
    A, B = rng.normal(size=(2, n_tr + n_ev, 4))
    t = 3.0 * A[:n_tr, 0] * B[:n_tr, 0] + 1.4 * A[:n_tr, 1] * B[:n_tr, 1] + 0.1 * rng.normal(size=n_tr)
    y = t + 3.0 * A[:n_tr, 2]

    perm = np.random.default_rng(np.random.SeedSequence([20261001, n_tr])).permutation(n_tr)
    held = np.sort(perm[0::5])
    assert int(held[0]) == 11 and int(held[1]) == 12
    y_changed = y.copy()
    y_changed[held[:2]] = y[held[:2][::-1]]

    bf_tr = _BlockBundle(
        blocks={"manual": A[:n_tr], "text_embed_sem": B[:n_tr]},
        feature_names={"manual": [f"a{j}" for j in range(4)], "text_embed_sem": [f"b{j}" for j in range(4)]},
        block_order=("manual", "text_embed_sem"),
    )
    bf_ev = _BlockBundle(
        blocks={"manual": A[n_tr:], "text_embed_sem": B[n_tr:]},
        feature_names={"manual": [f"a{j}" for j in range(4)], "text_embed_sem": [f"b{j}" for j in range(4)]},
        block_order=("manual", "text_embed_sem"),
    )
    inner_folds = np.arange(n_tr, dtype=np.int64) % 4

    def _run_arm_captured(y_vec: np.ndarray) -> dict[str, object]:
        cap: dict[str, object] = {}
        depth = [0]

        def _tracer(frame, event, arg):
            co = frame.f_code.co_name
            if co == "fit_crossfit_xmodal_bilinear_features":
                if event == "call":
                    depth[0] += 1
                elif event == "return":
                    depth[0] -= 1
            elif co == "_fit_fold_additive_residual" and depth[0] == 1 and event == "return":
                loc = frame.f_locals
                if loc.get("h_idx") == 0 and "r_fit_0" not in cap and isinstance(arg, tuple) and len(arg) == 3:
                    cap["r_fit_0"] = np.asarray(arg[0], dtype=np.float64).copy()
                    cap["used_add_0"] = bool(arg[2])
            elif co == "_fit_arm_outcome_models_set" and event == "return":
                loc = frame.f_locals
                if "Z_xa_tr" in loc:
                    cap["Z_xa_tr"] = np.asarray(loc["Z_xa_tr"], dtype=np.float64).copy()
                if "P_xa_tr" in loc:
                    cap["P_xa_tr"] = np.asarray(loc["P_xa_tr"], dtype=np.float64).copy()
                if "Z_xa_evs" in loc and loc["Z_xa_evs"]:
                    cap["Z_xa_va"] = np.asarray(loc["Z_xa_evs"][0], dtype=np.float64).copy()
            return _tracer

        rec: dict[str, object] = {}
        fb: list[dict[str, object]] = []
        prev = sys.gettrace()
        sys.settrace(_tracer)
        try:
            _fit_arm_outcome_models_set(
                bf_tr,
                bf_ev,
                None,
                y_vec,
                inner_folds,
                is_binary=False,
                mode="full",
                is_refit=False,
                seed=7,
                fallbacks=fb,
                stage_label="arm_test",
                v33_deep=True,
                use_r9_nonlinear_screen=True,
                use_r10_xmodal_bilin=True,
                use_r11_xmodal_k5_riesz=True,
                recorder=rec,
            )
        finally:
            sys.settrace(prev)
        cap["xmodal_spec"] = rec.get("xmodal_spec")
        return cap

    c_orig = _run_arm_captured(y)
    c_swap = _run_arm_captured(y_changed)
    assert c_orig.get("used_add_0") is True and c_swap.get("used_add_0") is True
    assert float(np.max(np.abs(c_swap["r_fit_0"] - c_orig["r_fit_0"]))) == 0.0
    z_orig = c_orig["Z_xa_tr"]
    z_swap = c_swap["Z_xa_tr"]
    assert isinstance(z_orig, np.ndarray) and isinstance(z_swap, np.ndarray)
    assert z_orig.shape[1] >= 2 and z_swap.shape == z_orig.shape
    for col_j in range(z_orig.shape[1]):
        assert float(np.max(np.abs(z_swap[held, col_j] - z_orig[held, col_j]))) == 0.0
    p_orig = c_orig.get("P_xa_tr")
    p_swap = c_swap.get("P_xa_tr")
    if isinstance(p_orig, np.ndarray) and p_orig.shape[1] > 0:
        assert isinstance(p_swap, np.ndarray) and p_swap.shape == p_orig.shape
        assert float(np.max(np.abs(p_swap[held, :] - p_orig[held, :]))) == 0.0
    # Deployment refit preserved and finite on evaluation batch
    assert c_orig["xmodal_spec"] is not None
    assert isinstance(c_orig.get("Z_xa_va"), np.ndarray)
    assert c_orig["Z_xa_va"].shape == (n_ev, z_orig.shape[1]) and np.all(np.isfinite(c_orig["Z_xa_va"]))

    # Also verify propensity & pooled outcome production callers have exact 0.0 held-out isolation!
    a_prob = expit(2.2 * A[:n_tr, 2] + 2.4 * A[:n_tr, 0] * B[:n_tr, 0])
    a_bin = (np.random.default_rng(721).uniform(size=n_tr) < a_prob).astype(np.float64)
    a_swap = a_bin.copy()
    # Find two opposite-arm indices inside held to guarantee a real swap
    i_h0 = next(int(idx) for idx in held if a_bin[idx] < 0.5)
    i_h1 = next(int(idx) for idx in held if a_bin[idx] > 0.5)
    a_swap[i_h0], a_swap[i_h1] = a_swap[i_h1], a_swap[i_h0]

    def _run_prop_z(a_vec: np.ndarray) -> np.ndarray:
        z_cap: list[np.ndarray] = []

        def _tr_p(frame, event, arg):
            if event == "return" and frame.f_code.co_name == "_fit_propensity_models_set":
                if "Z_xb_tr" in frame.f_locals:
                    z_cap.append(np.asarray(frame.f_locals["Z_xb_tr"], dtype=np.float64).copy())
            return _tr_p

        prev = sys.gettrace()
        sys.settrace(_tr_p)
        try:
            _fit_propensity_models_set(
                bf_tr, bf_ev, None, a_vec, y, inner_folds,
                mode="full", is_refit=False, seed=7, v33_deep=True,
                use_r9_nonlinear_screen=True, use_r10_xmodal_bilin=True,
                use_r11_xmodal_k5_riesz=True,
            )
        finally:
            sys.settrace(prev)
        return z_cap[0]

    zp_orig = _run_prop_z(a_bin)
    zp_swap = _run_prop_z(a_swap)
    assert zp_orig.shape[1] >= 1 and zp_swap.shape == zp_orig.shape
    for col_j in range(zp_orig.shape[1]):
        assert float(np.max(np.abs(zp_swap[held, col_j] - zp_orig[held, col_j]))) == 0.0

    # Pooled outcome caller ([y, s*y] two-target + additive residualization)
    def _run_pool_z(y_vec: np.ndarray) -> np.ndarray:
        z_cap: list[np.ndarray] = []

        def _tr_pl(frame, event, arg):
            if event == "return" and frame.f_code.co_name == "_fit_pooled_s_outcome_candidates":
                if "Z_xp_tr" in frame.f_locals:
                    z_cap.append(np.asarray(frame.f_locals["Z_xp_tr"], dtype=np.float64).copy())
            return _tr_pl

        prev = sys.gettrace()
        sys.settrace(_tr_pl)
        try:
            _fit_pooled_s_outcome_candidates(
                bf_tr, bf_ev, None, a_bin, y_vec, inner_folds,
                is_binary=False, is_refit=False, seed=7,
                use_r9_nonlinear_screen=True, use_r10_xmodal_bilin=True,
                use_r11_xmodal_k5_riesz=True,
            )
        finally:
            sys.settrace(prev)
        return z_cap[0]

    zpl_orig = _run_pool_z(y)
    zpl_swap = _run_pool_z(y_changed)
    assert zpl_orig.shape[1] >= 2 and zpl_swap.shape == zpl_orig.shape
    for col_j in range(zpl_orig.shape[1]):
        assert float(np.max(np.abs(zpl_swap[held, col_j] - zpl_orig[held, col_j]))) == 0.0


def test_r11_astra_m2_c2_p0_01_two_target_direction_isolation() -> None:
    """ASTRA11-M2-C2-P0-01: Two near-tied target directions must NEVER flip or leak held-out features."""
    rng = np.random.default_rng(719)
    n_tr, n_ev = 480, 9
    A, B = rng.normal(size=(2, n_tr + n_ev, 4))
    t1 = 2.4 * A[:n_tr, 0] * B[:n_tr, 0] + 3.0 * A[:n_tr, 2] + 0.1 * rng.normal(size=n_tr)
    t2 = 2.4 * A[:n_tr, 1] * B[:n_tr, 1] + 3.0 * B[:n_tr, 2] + 0.1 * rng.normal(size=n_tr)
    pools_tr = [("a", A[:n_tr]), ("b", B[:n_tr])]
    pools_ev = [[("a", A[n_tr:]), ("b", B[n_tr:])]]
    perm = np.random.default_rng(np.random.SeedSequence([20261001, n_tr])).permutation(n_tr)
    fold0 = np.sort(perm[0::5])

    t1_sw, t2_sw = t1.copy(), t2.copy()
    t1_sw[fold0[:4]] = t1_sw[fold0[:4][::-1]]
    t2_sw[fold0[:4]] = t2_sw[fold0[:4][::-1]]
    t1_sh, t2_sh = t1.copy(), t2.copy()
    t1_sh[fold0[:6]] += 5.0
    t2_sh[fold0[:6]] -= 5.0

    add_specs = [{"is_binary": False, "min_r2": 0.12}, {"is_binary": False, "min_r2": 0.12}]
    for max_f in (4, 1):
        z0, zev0, p0, _, d0 = fit_crossfit_xmodal_bilinear_features(
            pools_tr, pools_ev, [t1, t2], use_r11_k5=True, max_out_features=max_f,
            include_rbf=False, include_sparse=False, return_parents=True,
            additive_resid_specs=add_specs,
        )
        z1, _, p1, _, d1 = fit_crossfit_xmodal_bilinear_features(
            pools_tr, pools_ev, [t1_sw, t2_sw], use_r11_k5=True, max_out_features=max_f,
            include_rbf=False, include_sparse=False, return_parents=True,
            additive_resid_specs=add_specs,
        )
        z2, _, p2, _, d2 = fit_crossfit_xmodal_bilinear_features(
            pools_tr, pools_ev, [t1_sh, t2_sh], use_r11_k5=True, max_out_features=max_f,
            include_rbf=False, include_sparse=False, return_parents=True,
            additive_resid_specs=add_specs,
        )
        exp_cols = 1 if max_f == 1 else 2
        assert z0.shape[1] >= exp_cols and z1.shape == z0.shape and z2.shape == z0.shape
        assert d0["n_passed"] == d1["n_passed"] == d2["n_passed"]
        assert zev0[0].shape == (n_ev, z0.shape[1]) and np.all(np.isfinite(zev0[0]))
        for col_j in range(z0.shape[1]):
            assert float(np.max(np.abs(z1[fold0, col_j] - z0[fold0, col_j]))) == 0.0
            d_same = float(np.max(np.abs(z2[fold0, col_j] - z0[fold0, col_j])))
            d_flip = float(np.max(np.abs(z2[fold0, col_j] + z0[fold0, col_j])))
            assert min(d_same, d_flip) == 0.0
        if p0.shape[1] > 0:
            assert p1.shape == p0.shape and p2.shape == p0.shape
            assert float(np.max(np.abs(p1[fold0, :] - p0[fold0, :]))) == 0.0
            assert float(np.max(np.abs(p2[fold0, :] - p0[fold0, :]))) == 0.0
