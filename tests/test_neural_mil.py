"""Leakage, invariance, AST hygiene & end-to-end V3.5 integration tests for neural_mil.py."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from oci.swarm_pipeline.neural_mil import (
    fit_transform_fold_mil,
    prepare_mil_chunk_cache,
)
from oci.swarm_pipeline.neural_text import DEFAULT_CLINICAL_ENCODER_PATH
from oci.swarm_pipeline.schema import FactualStudy, PatientHistory, PatientNote
from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35, _swap_symmetric_folds

REPO_ROOT = Path(__file__).resolve().parents[1]
NEURAL_MIL_PATH = REPO_ROOT / "oci" / "swarm_pipeline" / "neural_mil.py"


def _toy_chunk_encoder(chunks: list[str]) -> np.ndarray:
    """Deterministic row-independent 12D encoder for fast exact leakage/invariance tests."""
    out = np.zeros((len(chunks), 12), dtype=np.float32)
    keys = (
        "routine", "biomarker_pos", "biomarker_neg", "frail", "independent",
        "renal_high", "renal_low", "stage_early", "stage_late", "fever", "cough", "pain",
    )
    for r, txt in enumerate(chunks):
        low = str(txt).lower()
        for j, kw in enumerate(keys):
            out[r, j] = 2.0 if kw in low else 0.05
        out[r, r % 12] += 0.01  # tiny deterministic tie-breaker on content? Wait: must be row-independent!
    # Ensure strict content-only row independence (overwrite any index dependence!)
    out = np.zeros((len(chunks), 12), dtype=np.float32)
    for r, txt in enumerate(chunks):
        low = str(txt).lower()
        for j, kw in enumerate(keys):
            out[r, j] = 2.0 if kw in low else 0.05
    return out


def _make_synthetic_note_study(n_ctx: int = 120, n_q: int = 24, outcome_type: str = "binary", seed: int = 7) -> FactualStudy:
    rng = np.random.default_rng(seed)
    h_all: list[PatientHistory] = []
    z1_all = rng.integers(0, 2, size=n_ctx + n_q)
    z2_all = rng.integers(0, 2, size=n_ctx + n_q)
    for i in range(n_ctx + n_q):
        notes = [
            PatientNote(day=-90.0, note_type="clinic", text="Routine visit with stable findings."),
            PatientNote(
                day=-45.0,
                note_type="path",
                text=f"Pathology note: {'biomarker_pos' if z1_all[i] else 'biomarker_neg'} and {'stage_late' if z2_all[i] else 'stage_early'}.",
            ),
            PatientNote(
                day=-10.0,
                note_type="clinic",
                text=f"Function: {'frail' if z2_all[i] else 'independent'}, {'renal_high' if z1_all[i] else 'renal_low'}.",
            ),
        ]
        h_all.append(PatientHistory(notes=tuple(notes)))

    p_a = np.where(z1_all[:n_ctx] == 1, 0.7, 0.3)
    A = (rng.random(n_ctx) < p_a).astype(np.int8)
    kw: dict = {}
    if outcome_type == "binary":
        p_y = np.clip(0.25 + 0.35 * z2_all[:n_ctx] + 0.2 * A * z1_all[:n_ctx] - 0.1 * A, 0.05, 0.95)
        Y = (rng.random(n_ctx) < p_y).astype(np.float64)
    elif outcome_type == "continuous":
        Y = 0.5 * z2_all[:n_ctx] + 0.4 * A * z1_all[:n_ctx] + rng.normal(0.0, 0.3, size=n_ctx)
    else:
        # Ensure realistic survival past horizon H=1.0 across both arms & subgroups so RMST is well-supported
        t_true = np.clip(0.95 - 0.25 * z2_all[:n_ctx] + 0.12 * A * z1_all[:n_ctx] + rng.normal(0.0, 0.25, size=n_ctx), 0.05, 1.2)
        c_time = rng.uniform(0.6, 1.6, size=n_ctx)
        t_obs = np.minimum(np.minimum(t_true, c_time), 1.0)
        ev = ((t_true <= c_time) & (t_true < 1.0)).astype(np.int8)
        Y = t_obs
        kw.update(event_time_ctx=t_obs, event_indicator_ctx=ev, rmst_horizon=1.0)

    st = FactualStudy(
        study_id=f"mil_syn_{outcome_type}",
        outcome_type=outcome_type,  # type: ignore[arg-type]
        modality="longitudinal_text_only",
        A_ctx=A,
        Y_ctx=Y,
        n_q=n_q,
        histories_ctx=tuple(h_all[:n_ctx]),
        histories_q=tuple(h_all[n_ctx:]),
        **kw,
    )
    st.validate()
    return st


def test_neural_mil_static_ast_zero_benchmarks_and_zero_np_empty() -> None:
    src = NEURAL_MIL_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("benchmarks")
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("benchmarks")
        elif isinstance(node, ast.Attribute) and node.attr == "empty":
            if isinstance(node.value, ast.Name) and node.value.id in ("np", "numpy"):
                pytest.fail(f"Forbidden np.empty at line {node.lineno}")


@pytest.mark.parametrize("outcome_type", ["binary", "continuous"])
def test_neural_mil_exact_zero_query_outer_val_and_inner_fold_leakage(outcome_type: str) -> None:
    """Verify EXACT 0.0 leakage from query, outer va, AND inner-fold Y_tr[in_folds == m] (Astra grade)."""
    st = _make_synthetic_note_study(n_ctx=100, n_q=16, outcome_type=outcome_type, seed=13)
    tr = np.arange(0, 80, dtype=np.int64)
    va = np.arange(80, 100, dtype=np.int64)
    a_tr = np.asarray(st.A_ctx, dtype=np.int64)[tr]
    y_tr = np.asarray(st.Y_ctx, dtype=np.float64)[tr]
    in_folds = _swap_symmetric_folds(a_tr, 5, seed=101)

    c1 = prepare_mil_chunk_cache(st, device="cpu", encode_fn=_toy_chunk_encoder)
    assert c1.active and c1.embed_dim == 12
    r1 = fit_transform_fold_mil(
        c1, tr, va, a_tr, y_tr, outcome_type, in_folds,
        mode="tier1_frozen", device="cpu", max_epochs_tier1=4, seed=0, fold_k=0,
    )
    exp_cols = 30 if outcome_type == "binary" else 29
    assert r1.Z_tr.shape == (80, exp_cols) and r1.Z_va.shape == (20, exp_cols) and r1.Z_q.shape == (16, exp_cols)
    assert np.all(np.isfinite(r1.Z_tr)) and np.all(np.isfinite(r1.Z_va)) and np.all(np.isfinite(r1.Z_q))

    # 1. Exact 0.0 query-batch leakage
    alt_q = tuple(
        PatientHistory(notes=(PatientNote(day=-5.0, note_type="x", text="Completely different fever cough pain."),))
        for _ in range(16)
    )
    st_alt_q = FactualStudy(
        st.study_id, st.outcome_type, st.modality, st.A_ctx, st.Y_ctx, 16,
        histories_ctx=st.histories_ctx, histories_q=alt_q,
    )
    c_q = prepare_mil_chunk_cache(st_alt_q, device="cpu", encode_fn=_toy_chunk_encoder)
    r_q = fit_transform_fold_mil(
        c_q, tr, va, a_tr, y_tr, outcome_type, in_folds,
        mode="tier1_frozen", device="cpu", max_epochs_tier1=4, seed=0, fold_k=0,
    )
    assert float(np.max(np.abs(r1.Z_tr - r_q.Z_tr))) == 0.0
    assert float(np.max(np.abs(r1.Z_va - r_q.Z_va))) == 0.0

    # 2. Exact 0.0 outer-validation leakage (replace va notes completely)
    alt_ctx = list(st.histories_ctx)
    for vi in va:
        alt_ctx[int(vi)] = PatientHistory(
            notes=(PatientNote(day=-3.0, note_type="x", text="Completely altered validation note fever pain."),)
        )
    st_alt_va = FactualStudy(
        st.study_id, st.outcome_type, st.modality, st.A_ctx, st.Y_ctx, 16,
        histories_ctx=tuple(alt_ctx), histories_q=st.histories_q,
    )
    c_va = prepare_mil_chunk_cache(st_alt_va, device="cpu", encode_fn=_toy_chunk_encoder)
    r_va = fit_transform_fold_mil(
        c_va, tr, va, a_tr, y_tr, outcome_type, in_folds,
        mode="tier1_frozen", device="cpu", max_epochs_tier1=4, seed=0, fold_k=0,
    )
    assert float(np.max(np.abs(r1.Z_tr - r_va.Z_tr))) == 0.0
    assert float(np.max(np.abs(r1.Z_q - r_va.Z_q))) == 0.0

    # 3. Exact 0.0 inner-fold label decoupling: perturb Y on inner fold m=0 -> Z_tr[in_folds == 0] MUST be 0.0 identical!
    y_tr_pert = y_tr.copy()
    mask_m0 = in_folds == 0
    if outcome_type == "binary":
        y_tr_pert[mask_m0] = 1.0 - y_tr_pert[mask_m0]
    else:
        y_tr_pert[mask_m0] = y_tr_pert[mask_m0] + 50.0
    r_pert = fit_transform_fold_mil(
        c1, tr, va, a_tr, y_tr_pert, outcome_type, in_folds,
        mode="tier1_frozen", device="cpu", max_epochs_tier1=4, seed=0, fold_k=0,
    )
    assert float(np.max(np.abs(r1.Z_tr[mask_m0] - r_pert.Z_tr[mask_m0]))) == 0.0


def test_neural_mil_exact_duplicate_burst_invariance_and_tabular_noop() -> None:
    st = _make_synthetic_note_study(n_ctx=80, n_q=12, outcome_type="binary", seed=21)
    burst_ctx = tuple(PatientHistory(notes=h.notes * 4) for h in st.histories_ctx)
    burst_q = tuple(PatientHistory(notes=h.notes * 4) for h in st.histories_q)
    st_burst = FactualStudy(
        st.study_id, st.outcome_type, st.modality, st.A_ctx, st.Y_ctx, st.n_q,
        histories_ctx=burst_ctx, histories_q=burst_q,
    )
    tr = np.arange(0, 64, dtype=np.int64)
    va = np.arange(64, 80, dtype=np.int64)
    a_tr = np.asarray(st.A_ctx, dtype=np.int64)[tr]
    y_tr = np.asarray(st.Y_ctx, dtype=np.float64)[tr]
    in_folds = _swap_symmetric_folds(a_tr, 3, seed=7)

    c1 = prepare_mil_chunk_cache(st, device="cpu", encode_fn=_toy_chunk_encoder)
    c2 = prepare_mil_chunk_cache(st_burst, device="cpu", encode_fn=_toy_chunk_encoder)
    r1 = fit_transform_fold_mil(c1, tr, va, a_tr, y_tr, "binary", in_folds, device="cpu", max_epochs_tier1=3, seed=0)
    r2 = fit_transform_fold_mil(c2, tr, va, a_tr, y_tr, "binary", in_folds, device="cpu", max_epochs_tier1=3, seed=0)
    assert float(np.max(np.abs(r1.Z_tr - r2.Z_tr))) == 0.0
    assert float(np.max(np.abs(r1.Z_va - r2.Z_va))) == 0.0
    assert float(np.max(np.abs(r1.Z_q - r2.Z_q))) == 0.0

    # Tabular-only study must gracefully no-op
    rng = np.random.default_rng(0)
    st_tab = FactualStudy(
        "tab_noop", "binary", "tabular_only",
        np.tile([0, 1], 40).astype(np.int8), rng.integers(0, 2, size=80).astype(float), 10,
        X_manual_ctx=rng.normal(size=(80, 4)), X_manual_q=rng.normal(size=(10, 4)),
    )
    ct = prepare_mil_chunk_cache(st_tab, device="cpu", encode_fn=_toy_chunk_encoder)
    assert ct.active is False and ct.fallback_reason == "no_notes_in_study"


@pytest.mark.parametrize("outcome_type", ["binary", "continuous", "rmst"])
def test_v35_end_to_end_fold_honest_mil_integration(outcome_type: str) -> None:
    st = _make_synthetic_note_study(n_ctx=100, n_q=16, outcome_type=outcome_type, seed=31)
    # Default SuperLearner MIL integration keeps frozen text_embed_* active (when enabled)
    est_sl = UnifiedCausalPipelineV35(
        n_folds=3,
        n_fold_jobs=1,
        use_neural_text=False,
        use_neural_numeric=False,
        use_neural_mil=True,
        mil_mode="tier1_frozen",
        mil_integration_mode="superlearner",
        mil_inner_folds=3,
        mil_max_epochs_tier1=3,
        mil_encode_fn=_toy_chunk_encoder,
        neural_device="cpu",
    )
    pred = est_sl.fit_predict(st, seed=0)
    pred.validate(16, outcome_type, horizon=1.0 if outcome_type == "rmst" else None)
    exp_cols = 30 if outcome_type == "binary" else 29
    assert pred.extra["neural_mil_active"] is True
    assert pred.extra["neural_mil_mode"] == "tier1_frozen"
    assert pred.extra["neural_mil_integration_mode"] == "superlearner"
    assert pred.extra["neural_mil_n_features"] == exp_cols
    assert est_sl.mil_replace_note_embedder is False

    # Legacy concat mode still replaces frozen text_embed_* when requested
    if outcome_type == "binary":
        est_leg = UnifiedCausalPipelineV35(
            n_folds=3,
            n_fold_jobs=1,
            use_neural_text=True,
            use_neural_numeric=False,
            use_neural_mil=True,
            mil_mode="tier1_frozen",
            mil_integration_mode="concat_legacy",
            mil_inner_folds=3,
            mil_max_epochs_tier1=3,
            mil_encode_fn=_toy_chunk_encoder,
            neural_device="cpu",
        )
        p_leg = est_leg.fit_predict(st, seed=0)
        p_leg.validate(16, outcome_type)
        assert p_leg.extra["neural_mil_active"] is True
        assert p_leg.extra["neural_mil_integration_mode"] == "concat_legacy"
        assert p_leg.extra["neural_text_active"] is False


@pytest.mark.skipif(
    not Path(DEFAULT_CLINICAL_ENCODER_PATH).exists(),
    reason="Local frozen TinyOncBERT checkpoint not available",
)
def test_v35_real_tinyoncbert_tier2_unfrozen_smoke() -> None:
    """Smoke-verify real non-LoRA unfrozen TinyOncBERT Tier 2 path end-to-end inside V3.5."""
    st = _make_synthetic_note_study(n_ctx=64, n_q=8, outcome_type="binary", seed=41)
    est = UnifiedCausalPipelineV35(
        n_folds=2,
        n_fold_jobs=1,
        use_neural_text=True,
        use_neural_numeric=False,
        use_neural_mil=True,
        mil_mode="tier2_unfrozen",
        mil_inner_folds=2,
        mil_top_k_chunks=4,
        mil_unfreeze_layers=2,
        mil_max_epochs_tier1=2,
        mil_max_epochs_tier2=2,
        neural_device="auto",
    )
    pred = est.fit_predict(st, seed=0)
    pred.validate(8, "binary")
    assert pred.extra["neural_mil_active"] is True
    assert pred.extra["neural_mil_mode"] == "tier2_unfrozen"
    assert pred.extra["neural_mil_effective_unfreeze_layers"] == 2
    assert pred.extra["neural_mil_n_features"] == 30


@pytest.mark.parametrize("m_in,outcome_type", [(3, "binary"), (3, "continuous"), (5, "binary")])
def test_v35_downstream_inner_fold_decoupling_exact_zero_with_mil(m_in: int, outcome_type: str) -> None:
    """Astra §1 / B1: Perturbing Y_tr[in_folds==0] causes EXACT 0.0 change on downstream V3.5 e_in/mu_in/c_in."""
    import dataclasses
    import sys
    from unittest.mock import patch

    import oci.swarm_pipeline.neural_mil as nm
    import oci.swarm_pipeline.unified_v3 as uv

    n_ctx = 96 if m_in == 3 else 150
    st = _make_synthetic_note_study(n_ctx=n_ctx, n_q=8, outcome_type=outcome_type, seed=13)
    outer = uv._swap_symmetric_folds(st.A_ctx, 3, seed=17)
    tr = np.flatnonzero(outer != 0)
    inner = uv._swap_symmetric_folds(st.A_ctx[tr], m_in, seed=101)
    h = inner == 0

    class _Done(Exception):
        pass

    def _capture(alter: bool) -> dict[str, np.ndarray]:
        y = st.Y_ctx.copy()
        if alter:
            y[tr[h]] = (1.0 - y[tr[h]]) if outcome_type == "binary" else (y[tr[h]] + 50.0)
        study = dataclasses.replace(st, Y_ctx=y)
        out: dict[str, np.ndarray] = {}
        orig_mil = nm.fit_transform_fold_mil
        orig_cate = uv._fit_cate_experts_set
        orig_mid = uv._fit_pooled_midpoint_inside_tr

        def _shortcut(*args, **kw):
            if kw["fold_k"] == 0:
                res = orig_mil(*args, **kw)
                out["selfZ"] = res.Z_tr[h].copy()
                return res
            return nm._empty_fold_mil(len(args[1]), len(args[2]), study.n_q)

        def _dispatch(jobs, **kw):
            jobs[0]["in_folds_override"] = inner
            uv._fit_outer_fold_universe(**jobs[0])
            raise _Done

        def _grab_cate(bf_tr, bf_va, bf_q, *args, **kw):
            f = sys._getframe(1).f_locals
            if kw.get("is_refit"):
                ys = float(f.get("y_scale_k", 1.0))
                out["e_in"] = f["e_in"][h].copy()
                out["mu0_in"] = f["mu0_in_raw"][h].copy()
                out["mu1_in"] = f["mu1_in_raw"][h].copy()
                for cnm, carr in f["c_in_base"].items():
                    out[f"c_{cnm}"] = (carr[h] * ys).copy()
            return orig_cate(bf_tr, bf_va, bf_q, *args, **kw)

        def _grab_mid(bf_tr, bf_va, bf_q, A_tr, Y_tr, mu0_in, mu1_in, mu0_va, mu1_va, mu0_q, mu1_q, tau_tr, in_f, **kw):
            f = sys._getframe(1).f_locals
            ys = float(f.get("y_scale_k", 1.0))
            yl = float(f.get("y_loc_k", 0.0))
            assert kw.get("inner_bundle_fn") is not None
            orig_sm = uv._solve_simplex_mse

            def _capture_B(B_in, ym_tr, **skw):
                out["mid_B_in"] = (B_in[h] * ys + yl).copy()
                return orig_sm(B_in, ym_tr, **skw)

            with patch.object(uv, "_solve_simplex_mse", _capture_B):
                orig_mid(
                    bf_tr, bf_va, bf_q, A_tr, Y_tr, mu0_in, mu1_in, mu0_va, mu1_va, mu0_q, mu1_q,
                    np.zeros_like(tau_tr), in_f, **kw,
                )
            raise _Done

        est = UnifiedCausalPipelineV35(
            n_folds=3,
            n_fold_jobs=1,
            use_neural_text=False,
            use_neural_numeric=False,
            use_neural_mil=True,
            mil_mode="tier1_frozen",
            mil_inner_folds=m_in,
            mil_max_epochs_tier1=4,
            mil_encode_fn=_toy_chunk_encoder,
            neural_device="cpu",
        )
        with (
            patch.object(uv, "_execute_outer_fold_universes", _dispatch),
            patch.object(uv, "_fit_cate_experts_set", _grab_cate),
            patch.object(uv, "_fit_pooled_midpoint_inside_tr", _grab_mid),
            patch.object(nm, "fit_transform_fold_mil", _shortcut),
        ):
            try:
                est.fit_predict(study, seed=0)
            except _Done:
                pass
        return out

    a, b = _capture(False), _capture(True)
    assert float(np.max(np.abs(a["selfZ"] - b["selfZ"]))) == 0.0
    assert float(np.max(np.abs(a["e_in"] - b["e_in"]))) == 0.0
    assert float(np.max(np.abs(a["mu0_in"] - b["mu0_in"]))) == 0.0
    assert float(np.max(np.abs(a["mu1_in"] - b["mu1_in"]))) == 0.0
    c_max = max(float(np.max(np.abs(a[k] - b[k]))) for k in a if k.startswith("c_"))
    assert c_max <= (1e-14 if outcome_type == "continuous" else 0.0)
    mid_diff = float(np.max(np.abs(a["mid_B_in"] - b["mid_B_in"])))
    assert mid_diff <= (1e-13 if outcome_type == "continuous" else 0.0)


def test_neural_mil_rmst_ipcw_ties_stage_b_null_and_fixed_batch_denom() -> None:
    """Astra §3 / B2: Event-first G_c(t-) ties, IPCW Stage B zero bias on diff censoring, & unbiased batching."""
    import torch
    import oci.swarm_pipeline.neural_mil as nm

    # 1. Event-before-censoring tie fixture -> rel weights [1, 1, 0, 2], mean 0.625
    t_tie, w_tie = nm._km_ipcw_rmst_targets(
        np.tile([0.25, 0.25, 0.25, 1.0], 2),
        np.tile([1, 1, 0, 0], 2),
        np.repeat([0, 1], 4),
    )
    assert np.allclose(w_tie[:4] / w_tie[0], [1.0, 1.0, 0.0, 2.0])
    assert abs(float(np.average(t_tie, weights=w_tie)) - 0.625) < 1e-12

    # 2. Differential follow-up pure null -> Stage B must emit 0.0 & accepted=False
    a = np.tile([0, 0, 1, 1], 50)
    y = np.where(np.arange(200) % 4 == 2, 0.2, 1.0)
    t_ip, w_ip = nm._km_ipcw_rmst_targets(y, np.zeros(200), a)
    c_mock = nm.MILStudyChunkCache(
        True, "test", 200, 0, 8, False, "mock",
        patient_chunk_ids=[[0] for _ in a],
        patient_chunk_days=[[-1.0] for _ in a],
        chunk_embs_f16=np.zeros((1, 8), np.float16),
    )
    ones = np.ones(len(a))
    mod_b, acc_b = nm._train_stage_b_effect_mil(
        nm._make_mil_modules()[1],
        np.arange(160), np.arange(160, 200),
        a, t_ip, ones * 0.5, ones, ones, "rmst", c_mock, np.zeros(8),
        w_all=w_ip, device=torch.device("cpu"), init_seed=1907, shuffle_seed=1907,
    )
    pred_b = nm._predict_stage_b_effect_mil(mod_b, np.arange(8), c_mock, np.zeros(8), device=torch.device("cpu"))
    assert acc_b is False and float(np.max(np.abs(pred_b))) < 1e-9

    # 3. Fixed train-fold IPCW denominator -> grouped == mixed == full batch loss
    a_t = torch.tensor([0.0, 1.0] * 16)
    y_t = torch.tensor([0.25] * 16 + [1.0] * 16)
    w_t = torch.tensor([1.0] * 16 + [4.0] * 16)
    r0 = float(w_t[a_t == 0].sum().item() / len(a_t))
    r1 = float(w_t[a_t == 1].sum().item() / len(a_t))

    def _bloss(rows: np.ndarray) -> float:
        zt = torch.zeros(len(rows))
        zb = torch.zeros(len(rows), 3)
        return float(
            nm._nuisance_loss_torch(
                zt, zt, zt, zb, zb, a_t[rows], y_t[rows], w_t[rows], "rmst",
                arm_w_rate0=r0, arm_w_rate1=r1,
            ).item()
        )

    idx32 = np.arange(32)
    l_full = _bloss(idx32)
    l_grp = 0.5 * (_bloss(idx32[:16]) + _bloss(idx32[16:]))
    l_mix = 0.5 * (_bloss(idx32[idx32 % 4 < 2]) + _bloss(idx32[idx32 % 4 >= 2]))
    assert abs(l_grp - l_full) < 1e-6 and abs(l_mix - l_full) < 1e-6


def test_neural_mil_same_day_order_swap_equivariance_splits_and_rng_isolation() -> None:
    """Astra §2.1 / §5.2 / B3 / B4: 0.0 note-order invariance, exact A-swap symmetry, disjoint splits, isolated RNG."""
    import dataclasses
    import torch
    import oci.swarm_pipeline.neural_mil as nm

    # 1. Disjoint, A-symmetric internal splits (including small n < 20 & single-arm guard)
    for n_sp in (16, 19, 20, 40, 80):
        a_sp = np.arange(n_sp) % 2
        g1, v1 = nm._split_train_early_stop(a_sp, 0)
        g2, v2 = nm._split_train_early_stop(1 - a_sp, 0)
        assert len(np.intersect1d(g1, v1)) == 0
        assert len(np.setxor1d(v1, v2)) == 0
        g3, ea3, eb3 = nm._split_train_es_a_es_b(a_sp, 0)
        assert len(np.intersect1d(g3, ea3)) == 0
        assert len(np.intersect1d(g3, eb3)) == 0
        assert len(np.intersect1d(ea3, eb3)) == 0
    # Single-sample minority arm must stay in train (never starved to 0!)
    a_imb = np.array([0] * 24 + [1], dtype=np.int64)
    g_i, v_i = nm._split_train_early_stop(a_imb, 0)
    assert int(np.sum(a_imb[g_i] == 1)) == 1 and len(v_i) == 0

    # 2. Same-day note-order invariance (0.0) & global PyTorch RNG isolation
    st = _make_synthetic_note_study(n_ctx=96, n_q=8, outcome_type="binary", seed=13)
    h_fwd = tuple(PatientHistory(notes=tuple(dataclasses.replace(n, day=-1.0) for n in h.notes)) for h in st.histories_ctx)
    h_rev = tuple(PatientHistory(notes=h.notes[::-1]) for h in h_fwd)
    c_fwd = prepare_mil_chunk_cache(dataclasses.replace(st, histories_ctx=h_fwd), device="cpu", encode_fn=_toy_chunk_encoder)
    c_rev = prepare_mil_chunk_cache(dataclasses.replace(st, histories_ctx=h_rev), device="cpu", encode_fn=_toy_chunk_encoder)
    tr, va = np.arange(64), np.arange(64, 96)
    a_tr, y_tr = st.A_ctx[tr], st.Y_ctx[tr]
    folds = _swap_symmetric_folds(a_tr, 3, seed=101)

    torch.manual_seed(12345)
    expected_next = float(torch.rand(1).item())
    torch.manual_seed(12345)
    r_fwd = fit_transform_fold_mil(c_fwd, tr, va, a_tr, y_tr, "binary", folds, device="cpu", max_epochs_tier1=4, build_inner_bundles=False)
    after_mil_next = float(torch.rand(1).item())
    assert after_mil_next == expected_next  # Global PyTorch RNG completely untouched!

    r_rev = fit_transform_fold_mil(c_rev, tr, va, a_tr, y_tr, "binary", folds, device="cpu", max_epochs_tier1=4, build_inner_bundles=False)
    assert float(np.max(np.abs(r_fwd.Z_va - r_rev.Z_va))) == 0.0

    # 3. End-to-end V3.5+MIL treatment-swap equivariance across binary, continuous, rmst (< 1e-6!)
    for ot in ("binary", "continuous", "rmst"):
        st_s = _make_synthetic_note_study(n_ctx=100, n_q=16, outcome_type=ot, seed=31)
        st_f = dataclasses.replace(st_s, A_ctx=(1 - st_s.A_ctx).astype(np.int8))
        est = UnifiedCausalPipelineV35(
            n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False,
            use_neural_mil=True, mil_mode="tier1_frozen", mil_inner_folds=3,
            mil_max_epochs_tier1=4, mil_encode_fn=_toy_chunk_encoder, neural_device="cpu",
        )
        p1, p2 = est.fit_predict(st_s, seed=0), est.fit_predict(st_f, seed=0)
        sc = float(np.std(st_s.Y_ctx)) if ot == "continuous" else 1.0
        err = max(
            abs(p1.ate + p2.ate),
            float(np.max(np.abs(p1.mu0 - p2.mu1))),
            float(np.max(np.abs(p1.mu1 - p2.mu0))),
            float(np.max(np.abs(p1.cate + p2.cate))),
        ) / max(sc, 1e-6)
        assert err < 1e-6, f"V3.5+MIL swap failed on {ot}: {err}"


def test_neural_mil_config_validation_query_only_noop_label_free_cache_and_tiny_n() -> None:
    """Astra §5.3 / M3: Reject invalid modes, ctx-only activation, label-free digest, accurate tiny-n provenance."""
    import dataclasses

    with pytest.raises(ValueError, match="Invalid mil_mode"):
        UnifiedCausalPipelineV35(use_neural_mil=True, mil_mode="tier2_unfrozn")
    with pytest.raises(ValueError, match="custom mil_encode_fn"):
        UnifiedCausalPipelineV35(use_neural_mil=True, mil_mode="tier2_unfrozen", mil_encode_fn=_toy_chunk_encoder)

    # Label-free cache digest: changing A_ctx / Y_ctx must NOT change text_digest!
    st = _make_synthetic_note_study(n_ctx=96, n_q=8, outcome_type="binary", seed=13)
    st_alt_y = dataclasses.replace(st, Y_ctx=1.0 - st.Y_ctx)
    c1 = prepare_mil_chunk_cache(st, device="cpu", encode_fn=_toy_chunk_encoder)
    c2 = prepare_mil_chunk_cache(st_alt_y, device="cpu", encode_fn=_toy_chunk_encoder)
    assert c1.text_digest == c2.text_digest

    # Query-only notes MUST NOT activate MIL or shift context ATE
    emp_ctx = dataclasses.replace(st, histories_ctx=(PatientHistory(notes=()),) * 96)
    emp_both = dataclasses.replace(emp_ctx, histories_q=(PatientHistory(notes=()),) * 8)
    est = UnifiedCausalPipelineV35(
        n_folds=2, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False,
        use_neural_mil=True, mil_mode="tier1_frozen", mil_inner_folds=3,
        mil_max_epochs_tier1=3, mil_encode_fn=_toy_chunk_encoder, neural_device="cpu",
    )
    p_eb = est.fit_predict(emp_both, seed=0)
    p_oq = est.fit_predict(emp_ctx, seed=0)
    assert p_oq.extra["neural_mil_active"] is False
    assert abs(p_eb.ate - p_oq.ate) == 0.0

    # Tiny-n (n_tr < 24 -> 0 MIL cols): must report active=False, mode=None, explicit fallback reason
    st_tiny = _make_synthetic_note_study(n_ctx=32, n_q=8, outcome_type="binary", seed=13)
    p_tiny = est.fit_predict(st_tiny, seed=0)
    assert p_tiny.extra["neural_mil_active"] is False
    assert p_tiny.extra["neural_mil_n_features"] == 0
    assert p_tiny.extra["neural_mil_mode"] is None
    assert p_tiny.extra["neural_mil_fallback_reason"] == "insufficient_tr_rows_for_mil"


@pytest.mark.skipif(
    not Path(DEFAULT_CLINICAL_ENCODER_PATH).exists(),
    reason="Local frozen TinyOncBERT checkpoint not available",
)
def test_neural_mil_direct_token_id_no_truncation_and_zero_layer_frozen_tier2() -> None:
    """Astra §4 / §5.1 / §5.3: Direct token-ID chunking preserves trailing word; mil_unfreeze_layers=0 works."""
    import oci.swarm_pipeline.neural_mil as nm

    prefix = "patient " * 49 + "denies " + "patient " * 60
    hs = tuple(PatientHistory(notes=(PatientNote(-1.0, "clinic", prefix + w),)) for w in ("falls", "pain"))
    st = FactualStudy(
        "tok_cov", "binary", "longitudinal_text_only",
        np.array([0, 1] * 16, dtype=np.int8), np.array([0, 1] * 16, dtype=np.float64), 2,
        histories_ctx=hs * 16, histories_q=hs,
    )
    cache = prepare_mil_chunk_cache(st, model_path=DEFAULT_CLINICAL_ENCODER_PATH, need_token_ids=True, device="cpu", use_cache=False)
    assert cache.active and cache.tok_ids is not None and cache.chunk_embs_f16 is not None
    x_c, y_c = cache.patient_chunk_ids[:2]
    assert not np.array_equal(cache.tok_ids[x_c], cache.tok_ids[y_c])
    assert float(np.max(np.abs(cache.chunk_embs_f16[x_c] - cache.chunk_embs_f16[y_c]))) > 1e-3

    # Matched frozen Tier 2 control (mil_unfreeze_layers=0 -> 0 trainable BERT parameters)
    _, _, UnfrozenCls = nm._make_mil_modules()
    mod0 = UnfrozenCls(DEFAULT_CLINICAL_ENCODER_PATH, unfreeze_layers=0)
    assert sum(p.numel() for p in mod0.bert.parameters() if p.requires_grad) == 0
    assert mod0.effective_unfreeze_layers == 0


def test_neural_mil_astra_2026_12_22_stage_b_subfold_val_only_and_conditional_rmst() -> None:
    """Astra 2026-12-22 §2.2, §2.3 & §3.3 (A22-4, A22-5, A22-6): exact subfold isolation, tr-only gate, cond RMST."""
    import dataclasses
    from unittest.mock import patch
    import torch
    import oci.swarm_pipeline.neural_mil as m

    # 1. A22-4 (§2.2): Stage B internal 2-fold preprocessing has exact 0.0 subfold leakage (cont, rmst, bin)
    class _Stop(Exception):
        pass

    def _run_stage_b_probe(ot: str, alter: bool) -> dict[str, np.ndarray]:
        st = _make_synthetic_note_study(96, 8, ot, 13)
        cache = m.prepare_mil_chunk_cache(st, encode_fn=_toy_chunk_encoder, device="cpu")
        g, _, _ = m._split_train_es_a_es_b(st.A_ctx, seed=7)
        idx = g[m._swap_symmetric_2fold(st.A_ctx[g], seed=564) == 0]
        a = st.A_ctx.copy()
        y = st.Y_ctx.copy()
        t = ev = None
        if ot == "rmst":
            t = st.event_time_ctx.copy()
            ev = st.event_indicator_ctx.copy()
            if alter:
                t[idx] = 0.5
                ev[idx] = 0
        elif alter:
            y[idx] = (1 - y[idx]) if ot == "binary" else (y[idx] + 3.0)
        A_cls, B_cls, C_cls = m._make_mil_modules()
        z: dict[str, np.ndarray] = {}
        ys = y.copy()

        def _grab(cls, tr, es, a_i, y_i, e_i, m0_i, m1_i, *ar, **kw):
            for k, arr in (("e", e_i), ("m0", m0_i), ("m1", m1_i)):
                z[k] = arr[idx].copy()
                if ot == "continuous" and k != "e":
                    z[k] = z[k] * np.std(ys[g]) + np.mean(ys[g])
            raise _Stop

        with patch.object(m, "_train_stage_b_effect_mil", _grab):
            try:
                m._fit_one_mil_unit(
                    np.arange(96), {"q": np.arange(96, 104)}, a, y, t, ev, ot, cache,
                    SharpNuisanceMIL=A_cls, SharpEffectMIL=B_cls, UnfrozenCls=C_cls,
                    use_tier2=False, device=torch.device("cpu"), top_k_chunks=4, unfreeze_layers=0,
                    max_epochs_tier1=4, max_epochs_tier2=1, init_seed_nuis=701, init_seed_eff=1907,
                    split_seed=7, shuffle_seed=5,
                )
            except _Stop:
                pass
        return z

    for ot in ("continuous", "rmst", "binary"):
        z0, z1 = _run_stage_b_probe(ot, False), _run_stage_b_probe(ot, True)
        for k in ("e", "m0", "m1"):
            assert float(np.max(np.abs(z0[k] - z1[k]))) < 1e-12, f"A22-4 {ot} {k} leaked"

    # 2. A22-5 (§2.3): Validation-only notes MUST NOT activate MIL on empty training fold
    study = _make_synthetic_note_study(96, 8, "binary", 13)
    tr, va = np.arange(64), np.arange(64, 96)
    emp = PatientHistory(notes=())
    h_val = [emp] * 96
    h_val[64] = study.histories_ctx[64]
    s_val = dataclasses.replace(study, histories_ctx=tuple(h_val), histories_q=(emp,) * 8)
    c_val = m.prepare_mil_chunk_cache(s_val, encode_fn=_toy_chunk_encoder, device="cpu")
    res_val = m.fit_transform_fold_mil(
        c_val, tr, va, s_val.A_ctx[tr], s_val.Y_ctx[tr], "binary",
        _swap_symmetric_folds(s_val.A_ctx[tr], 3, seed=101), device="cpu", max_epochs_tier1=2,
    )
    assert res_val.Z_tr.shape == (64, 0) and res_val.Z_va.shape == (32, 0)

    # 3. A22-6 (§3.3): Conditional censoring weights eliminate covariate-dependent Stage B RMST bias
    x, a, u_v, v = np.tile(np.indices((2, 2, 2, 2)).reshape(4, -1), (1, 25))
    t_r = np.where((x == 1) & (u_v == 0), 0.25, 1.0)
    mu_r = np.where(x == 1, 0.625, 1.0)
    c_r = np.where((a == 1) & (x == 1) & (v == 0), 0.5, 1.0)
    y_r = np.minimum(t_r, c_r)
    e_r = (t_r == 0.25).astype(np.int8)
    tr8, es8 = np.arange(320), np.arange(320, 400)
    cm = m._fit_conditional_censoring_model(y_r[tr8], e_r[tr8], a[tr8], x[tr8, None].astype(float))
    yt_c, w_cond = m._apply_conditional_censoring_model(y_r, e_r, a, x[:, None].astype(float), cm)
    cache8 = m.MILStudyChunkCache(
        True, "test", 400, 0, 8, False, "mock",
        patient_chunk_ids=[[0] for _ in a], patient_chunk_days=[[-1.0] for _ in a],
        chunk_embs_f16=np.zeros((1, 8), np.float16),
    )
    mod, ok = m._train_stage_b_effect_mil(
        m._make_mil_modules()[1], tr8, es8, a, yt_c, x * 0.0 + 0.5, mu_r, mu_r, "rmst",
        cache8, np.zeros(8), w_all=w_cond, device=torch.device("cpu"), init_seed=1907, shuffle_seed=1907,
    )
    delta_est = m._predict_stage_b_effect_mil(mod, np.arange(2), cache8, np.zeros(8), device=torch.device("cpu"))
    assert ok is False and float(np.max(np.abs(delta_est))) < 0.002


def test_neural_mil_astra_dd3ae76a_d22_4_arm_ipcw_normalization_and_highdim_censoring() -> None:
    """Astra dd3ae76a §4.1–§4.2 (D22-4): All-row Hajek arm IPCW calibration + supervised high-d censoring."""
    import torch
    import oci.swarm_pipeline.neural_mil as m

    # 1. Astra Appendix #6: 50% independent treated censoring + common misspecified prognosis mu=0.6
    a = np.tile([0, 1, 0, 1], 100)
    y = np.tile([0.8, 0.8, 0.8, 0.4], 100)
    e = (y == 0.8).astype(np.int8)
    x0 = np.zeros(len(a), dtype=np.float64)
    mu = np.full(len(a), 0.6, dtype=np.float64)
    tr, es = np.arange(320), np.arange(320, 400)

    cm0 = m._fit_conditional_censoring_model(y[tr], e[tr], a[tr], x0[tr, None])
    yt, w_ipcw = m._apply_conditional_censoring_model(y, e, a, x0[:, None], cm0)
    np.testing.assert_allclose(w_ipcw[:4], [1.0, 2.0, 1.0, 0.0], atol=1e-12)

    cache0 = m.MILStudyChunkCache(
        True, "test", 400, 0, 8, False, "mock",
        patient_chunk_ids=[[0] for _ in a],
        patient_chunk_days=[[-1.0] for _ in a],
        chunk_embs_f16=np.zeros((1, 8), dtype=np.float16),
    )
    mod0, ok0 = m._train_stage_b_effect_mil(
        m._make_mil_modules()[1], tr, es, a, yt, np.full(len(a), 0.5), mu, mu, "rmst",
        cache0, np.zeros(8), w_all=w_ipcw, device=torch.device("cpu"), init_seed=1907, shuffle_seed=1907,
    )
    delta0 = m._predict_stage_b_effect_mil(mod0, np.arange(2), cache0, np.zeros(8), device=torch.device("cpu"))
    assert ok0 is False and float(np.max(np.abs(delta0))) < 1e-6

    # 2. Astra Appendix #7: 1 informative censoring predictor + 32 & 384 Gaussian noise cols
    x7, a7, u7, v7 = np.tile(np.indices((2, 2, 2, 2)).reshape(4, -1), (1, 25))
    t7 = np.where((x7 == 1) & (u7 == 0), 0.25, 1.0)
    mu7 = np.where(x7 == 1, 0.625, 1.0)
    c7 = np.where((a7 == 1) & (x7 == 1) & (v7 == 0), 0.5, 1.0)
    y7 = np.minimum(t7, c7)
    e7 = (t7 == 0.25).astype(np.int8)
    ids7 = np.arange(len(t7))

    def _eval_highdim(z_mat: np.ndarray) -> tuple[list[str], float, float]:
        w_out = np.zeros(len(a7), dtype=np.float64)
        modes: list[str] = []
        for split_i in (0, 1):
            tr_m = (ids7 // 16) % 2 == split_i
            mod = m._fit_conditional_censoring_model(y7[tr_m], e7[tr_m], a7[tr_m], z_mat[tr_m])
            modes.append(str(mod[1]["mode"]))
            _, w_out[~tr_m] = m._apply_conditional_censoring_model(y7[~tr_m], e7[~tr_m], a7[~tr_m], z_mat[~tr_m], mod)

        def _score(w_v: np.ndarray, r_v: np.ndarray) -> float:
            return float((w_v * (a7 - 0.5) * (y7 - r_v)).sum() / (w_v * (a7 - 0.5) ** 2).sum())

        return modes, _score(w_out, mu7), _score(w_out, mu7 - 0.2)

    for j_noise in (32, 384):
        for sd in range(5):
            z_d = np.column_stack((x7, np.random.default_rng(sd).normal(size=(len(x7), j_noise))))
            modes_d, sc_true, sc_shift = _eval_highdim(z_d)
            assert modes_d == ["cond", "cond"], f"Unexpected KM fallback at j={j_noise}, seed={sd}"
            assert abs(sc_true) < 0.022 and abs(sc_shift) < 0.028

    # 3. Pure noise covariates fall back cleanly to KM (no overfitting)
    z_pure = np.random.default_rng(99).normal(size=(len(y), 64))
    mod_pure = m._fit_conditional_censoring_model(y[tr], e[tr], a[tr], z_pure[tr])
    assert mod_pure[1]["mode"] == "km"


def test_v35_phase4_mil_superlearner_and_repr_modes_isolation_and_swap() -> None:
    """Phase 4 Proposal 2: MIL SuperLearner (c) & (c+) keep frozen text active, swap-equivariant, & 0.0 App #4 leak."""
    import dataclasses
    import sys
    from unittest.mock import patch
    import oci.swarm_pipeline.neural_mil as nm
    import oci.swarm_pipeline.unified_v3 as uv
    from oci.swarm_pipeline.neural_text import FrozenClinicalNoteEmbedder

    # 1. Projector swap invariance + modality screen cap <= 4 with NO Pass-1 diversity floor
    rng = np.random.default_rng(2026)
    n_p = 80
    b_raw = rng.normal(size=(n_p, 24))
    feat_names = (
        ["mil__logit_e", "mil__prob_e", "mil__mu0", "mil__mu1", "mil__eff_cate"]
        + [f"mil__b{j:02d}" for j in range(24)]
    )
    le_a = rng.normal(size=n_p)
    pe_a = 1.0 / (1.0 + np.exp(-le_a))
    Z_a = np.column_stack(
        [
            le_a,
            pe_a,
            rng.uniform(0.2, 0.8, size=n_p),
            rng.uniform(0.2, 0.8, size=n_p),
            rng.normal(size=n_p),
            b_raw,
        ]
    )
    # Treatment swap negates logit_e & eff_cate, flips prob_e -> 1 - prob_e, swaps (mu0, mu1)
    Z_b = Z_a.copy()
    Z_b[:, 0] = -Z_a[:, 0]
    Z_b[:, 1] = 1.0 - Z_a[:, 1]
    Z_b[:, 2], Z_b[:, 3] = Z_a[:, 3].copy(), Z_a[:, 2].copy()
    Z_b[:, 4] = -Z_a[:, 4]
    proj_a = uv._fit_mil_repr_projector(Z_a, feat_names, "binary", max_dim=6)
    proj_b = uv._fit_mil_repr_projector(Z_b, feat_names, "binary", max_dim=6)
    assert proj_a is not None and proj_b is not None
    R_a, r_names = uv._apply_mil_repr_projector(Z_a, proj_a)
    R_b, _ = uv._apply_mil_repr_projector(Z_b, proj_b)
    assert R_a.shape == (n_p, 6) and len(r_names) == 6
    # Column-wise up-to-sign invariance -> exact Gram matrix match!
    assert float(np.max(np.abs(R_a @ R_a.T - R_b @ R_b.T))) < 1e-10

    # Verify <= 4 cap and zero Pass-1 floor for neural_mil_repr inside _modality_balanced_screen_cols
    X_man = rng.normal(size=(n_p, 40))
    bf_cap = uv._BlockBundle(
        {"manual": X_man, "neural_mil_repr": R_a},
        {"manual": [f"m_{j}" for j in range(40)], "neural_mil_repr": r_names},
        ("manual", "neural_mil_repr"),
    )
    Xc_cap = bf_cap.compact_matrix()
    # Case A: huge scores on neural_mil_repr -> strictly capped at <= 4 slots
    sc_hi = np.concatenate([np.full(40, 1.0), np.full(6, 100.0)])
    sel_hi = uv._modality_balanced_screen_cols(bf_cap, Xc_cap, sc_hi, min_k=4, max_k=20)
    assert int(np.sum(sel_hi >= 40)) <= 4
    # Case B: zero scores on neural_mil_repr -> NO Pass-1 diversity floor forces it in
    sc_lo = np.concatenate([np.full(40, 50.0), np.zeros(6)])
    sel_lo = uv._modality_balanced_screen_cols(bf_cap, Xc_cap, sc_lo, min_k=4, max_k=20)
    assert int(np.sum(sel_lo >= 40)) == 0

    # 2. Both superlearner (c) and superlearner_repr (c+) keep frozen text active AND preserve swap equivariance!
    def _toy_note_enc(texts):
        out = np.zeros((len(texts), 12), dtype=np.float32)
        for i, txt in enumerate(texts):
            out[i, 0] = 1.0 if "severe" in txt.lower() else -1.0
            out[i, 1] = 1.0 if "benefit" in txt.lower() else -1.0
            out[i, 2] = float(len(txt) % 13) / 13.0
        return out

    note_emb = FrozenClinicalNoteEmbedder(
        encode_fn=_toy_note_enc, encode_fn_id="toy_p4_sl_txt", use_global_cache=False, novel_svd_dim=4
    )
    for mode_m in ("superlearner", "superlearner_repr"):
        for ot in ("binary", "continuous"):
            st = _make_synthetic_note_study(n_ctx=96, n_q=12, outcome_type=ot, seed=51)
            st_sw = dataclasses.replace(st, A_ctx=(1 - st.A_ctx).astype(np.int8))
            est = UnifiedCausalPipelineV35(
                n_folds=3,
                n_fold_jobs=1,
                use_neural_text=True,
                note_embedder=note_emb,
                use_neural_numeric=False,
                use_neural_mil=True,
                mil_mode="tier1_frozen",
                mil_integration_mode=mode_m,
                mil_repr_dim=6,
                mil_inner_folds=3,
                mil_max_epochs_tier1=3,
                mil_encode_fn=_toy_chunk_encoder,
                neural_device="cpu",
            )
            p1 = est.fit_predict(st, seed=0)
            p2 = est.fit_predict(st_sw, seed=0)
            p1.validate(12, ot)
            assert p1.extra["neural_mil_active"] is True
            assert p1.extra["neural_text_active"] is True  # Frozen text NEVER dropped in SL modes!
            assert p1.extra["neural_mil_integration_mode"] == mode_m
            scale = max(float(np.std(st.Y_ctx)), 1.0)
            assert abs(p1.ate + p2.ate) / scale < 1e-6
            assert float(np.max(np.abs(p1.cate + p2.cate))) / scale < 1e-6
            assert float(np.max(np.abs(p1.mu0 - p2.mu1))) / scale < 1e-6
            assert float(np.max(np.abs(p1.propensity_q + p2.propensity_q - 1.0))) < 1e-6

    # 3. Exact 0.0 Astra App #4 isolation for superlearner_repr mode (Y_tr[in_folds==0] perturbation)
    st_iso = _make_synthetic_note_study(n_ctx=96, n_q=8, outcome_type="binary", seed=13)
    outer = uv._swap_symmetric_folds(st_iso.A_ctx, 3, seed=17)
    tr = np.flatnonzero(outer != 0)
    inner = uv._swap_symmetric_folds(st_iso.A_ctx[tr], 3, seed=101)
    h = inner == 0

    class _Done(Exception):
        pass

    def _cap_repr(alter: bool) -> dict[str, np.ndarray]:
        y = st_iso.Y_ctx.copy()
        if alter:
            y[tr[h]] = 1.0 - y[tr[h]]
        out: dict[str, np.ndarray] = {}
        orig_cate = uv._fit_cate_experts_set

        def _dispatch(jobs, **kw):
            jobs[0]["in_folds_override"] = inner
            uv._fit_outer_fold_universe(**jobs[0])
            raise _Done

        def _grab(bf_tr, bf_va, bf_q, *args, **kw):
            if kw.get("is_refit"):
                f = sys._getframe(1).f_locals
                out["e_in"] = f["e_in"][h].copy()
                out["mu0_in"] = f["mu0_in_raw"][h].copy()
                out["mu1_in"] = f["mu1_in_raw"][h].copy()
                for cnm, carr in f["c_in_base"].items():
                    out[f"c_{cnm}"] = carr[h].copy()
                raise _Done
            return orig_cate(bf_tr, bf_va, bf_q, *args, **kw)

        est_r = UnifiedCausalPipelineV35(
            n_folds=3,
            n_fold_jobs=1,
            use_neural_text=False,
            use_neural_numeric=False,
            use_neural_mil=True,
            mil_mode="tier1_frozen",
            mil_integration_mode="superlearner_repr",
            mil_repr_dim=6,
            mil_inner_folds=3,
            mil_max_epochs_tier1=3,
            mil_encode_fn=_toy_chunk_encoder,
            neural_device="cpu",
        )
        with patch.object(uv, "_execute_outer_fold_universes", _dispatch), patch.object(uv, "_fit_cate_experts_set", _grab):
            try:
                est_r.fit_predict(dataclasses.replace(st_iso, Y_ctx=y), seed=0)
            except _Done:
                pass
        return out

    ra, rb = _cap_repr(False), _cap_repr(True)
    assert ra and set(ra) == set(rb)
    for k in ra:
        assert float(np.max(np.abs(ra[k] - rb[k]))) == 0.0, f"superlearner_repr App #4 leak on {k}"


def test_mil_astra_8cbc0ed6_a8c4_aligned_subsplits_all_4_stages_m2_m3_m5() -> None:
    """Astra 8cbc0ed6 §4.1 (Probe 6 / A8C-4): exact 0.0 s_va outcome-flip invariance across M_in in {2,3,5}."""
    import dataclasses
    import sys
    from unittest.mock import patch
    import oci.swarm_pipeline.unified_v3 as uv
    from oci.swarm_pipeline.neural_mil import _swap_symmetric_2fold

    st = _make_synthetic_note_study(150, 8, "binary", 13)
    tr = np.where(uv._swap_symmetric_folds(st.A_ctx, 3, seed=17) != 0)[0]

    class _Stop(Exception):
        pass

    for int_mode in ("superlearner", "superlearner_repr"):
        for n_in in (3, 5, 2):
            in_f = uv._swap_symmetric_folds(st.A_ctx[tr], n_in, seed=101)
            itr = tr[in_f != 0]
            sf_expect = in_f[in_f != 0] if n_in == 3 else _swap_symmetric_2fold(st.A_ctx[itr], seed=701 + 1511)
            idx = sf_expect == sf_expect.min()

            def _capture(flip: bool) -> dict[str, dict[str, np.ndarray]]:
                y = st.Y_ctx.copy()
                if flip:
                    y[itr[idx]] = 1.0 - y[itr[idx]]
                caps: dict[str, dict[str, np.ndarray]] = {}
                orig_sw = uv._fit_simplex_weights
                orig_sm = uv._solve_simplex_mse
                orig_smc = uv._solve_simplex_mse_core

                def _hook_sw(*a, **kw):
                    f1 = sys._getframe(1).f_locals
                    f2 = sys._getframe(2).f_locals
                    if "E_mj_mat" in f1 and "E_sub" in f1 and "stage2" not in caps and int(f1.get("j_f", -1)) == 0:
                        assert np.array_equal(f1["sf"], sf_expect)
                        caps["stage2"] = {k: v[idx].copy() for k, v in f1["E_sub"].items()}
                    elif "E_mj" in f1 and "e_single" in f1 and "stage2" not in caps and int(f1.get("j_f", -1)) == 0:
                        caps["stage2"] = {nm: f1["E_a_from_b"][:, j].copy() for j, nm in enumerate(f1["e_names"])}
                    if "M0_s" in f2 and "stage3_m0" not in caps and int(f2.get("j_f", -1)) == 0:
                        assert np.array_equal(f2["sf"], sf_expect)
                        caps["stage3_m0"] = {k: v[idx].copy() for k, v in f2["M0_s"].items()}
                        caps["stage3_m1"] = {k: v[idx].copy() for k, v in f2["M1_s"].items()}
                    elif "M0_a_from_b" in f2 and "stage3_m0" not in caps and int(f2.get("j_f", -1)) == 0:
                        caps["stage3_m0"] = {nm: f2["M0_a_from_b"][:, j].copy() for j, nm in enumerate(f2["m_names"])}
                        caps["stage3_m1"] = {nm: f2["M1_a_from_b"][:, j].copy() for j, nm in enumerate(f2["m_names"])}
                    return orig_sw(*a, **kw)

                def _hook_sm(*a, **kw):
                    d = sys._getframe(1).f_locals
                    if "C_itr_m" in d and "c_sub_m" in d and "stage5" not in caps and int(d.get("mi", -1)) == 0:
                        assert np.array_equal(d["sub_f_m"], sf_expect) and d["mil_sl_active"]
                        caps["stage5"] = {k: v[idx].copy() for k, v in d["c_sub_m"].items()}
                    return orig_sm(*a, **kw)

                def _hook_smc(*a, **kw):
                    d = sys._getframe(1).f_locals
                    if "mj_oof" in d and "stage6" not in caps and int(d.get("mi", -1)) == 0:
                        assert np.array_equal(d["sf_m"], sf_expect)
                        caps["stage6"] = {k: v[idx].copy() for k, v in d["mj_oof"].items()}
                        raise _Stop
                    return orig_smc(*a, **kw)

                def _first(jobs, **kw):
                    uv._fit_outer_fold_universe(**jobs[0])

                est = UnifiedCausalPipelineV35(
                    n_folds=3,
                    n_fold_jobs=1,
                    use_neural_text=False,
                    use_neural_numeric=False,
                    use_neural_mil=True,
                    mil_encode_fn=_toy_chunk_encoder,
                    mil_max_epochs_tier1=4,
                    neural_device="cpu",
                    mil_inner_folds=n_in,
                    mil_integration_mode=int_mode,
                )
                with (
                    patch.object(uv, "_fit_simplex_weights", _hook_sw),
                    patch.object(uv, "_solve_simplex_mse", _hook_sm),
                    patch.object(uv, "_solve_simplex_mse_core", _hook_smc),
                    patch.object(uv, "_execute_outer_fold_universes", _first),
                ):
                    try:
                        est.fit_predict(dataclasses.replace(st, Y_ctx=y), seed=0)
                    except _Stop:
                        pass
                return caps

            p0, p1 = _capture(False), _capture(True)
            for stg in ("stage2", "stage3_m0", "stage3_m1", "stage5", "stage6"):
                assert stg in p0 and stg in p1
                mil_keys = [k for k in p0[stg] if "mil" in k]
                assert mil_keys, f"Expected MIL candidate in {stg}"
                # F49-3 (Astra 4915faa0 §5.1): assert exact 0.0 across ALL candidates in Stage 6 too (no exemption!)
                if stg == "stage6":
                    for req_k in ("b_arm_mid", "b_block", "b_sparse", "b_pair_spline", "b_lgb", "b_mil"):
                        assert req_k in p0[stg], f"Missing Stage 6 candidate {req_k}"
                for k in p0[stg]:
                    raw_d = float(np.max(np.abs(p0[stg][k] - p1[stg][k])))
                    cen_d = float(np.max(np.abs((p0[stg][k] - p0[stg][k].mean()) - (p1[stg][k] - p1[stg][k].mean()))))
                    assert raw_d == 0.0 and cen_d == 0.0, f"Leak in {int_mode} M_in={n_in} {stg}.{k}: raw={raw_d}, cen={cen_d}"


def test_mil_inner_sub_tr_means_binary_scale_parity_m5() -> None:
    """#450/#451: Binary inner_sub_tr_means['eff'] must match probability-difference mil__eff_cate (not raw log-OR)."""
    import oci.swarm_pipeline.unified_v3 as uv
    from oci.swarm_pipeline.neural_mil import (
        _assemble_mil_feature_matrix,
        fit_transform_fold_mil,
        prepare_mil_chunk_cache,
    )

    # Strong binary treatment effect so raw DINA log-OR (mil__eff_delta) >> probability difference (mil__eff_cate)
    rng = np.random.default_rng(77)
    st = _make_synthetic_note_study(240, 8, "binary", 77)
    # Amplify binary effect cleanly on strong signal
    a_ctx = st.A_ctx.astype(np.int8)
    y_strong = (rng.uniform(size=len(a_ctx)) < np.where(a_ctx == 1, 0.85, 0.15)).astype(np.float64)
    cache = prepare_mil_chunk_cache(st, device="cpu", encode_fn=_toy_chunk_encoder)
    outer_f = uv._swap_symmetric_folds(a_ctx, 3, seed=17)
    tr = np.where(outer_f != 0)[0]
    va = np.where(outer_f == 0)[0]
    in_f = uv._swap_symmetric_folds(a_ctx[tr], 5, seed=101)
    res = fit_transform_fold_mil(
        cache,
        tr,
        va,
        a_ctx[tr],
        y_strong[tr],
        "binary",
        in_f,
        mode="tier1_frozen",
        device="cpu",
        max_epochs_tier1=8,
        seed=0,
        fold_k=0,
        build_inner_bundles=True,
    )
    idx_cate = res.feature_names.index("mil__eff_cate")
    idx_delta = res.feature_names.index("mil__eff_delta")
    idx_td = res.feature_names.index("mil__t_diff")
    # Confirm raw log-OR scale genuinely diverges from probability-difference scale on this strong-signal study
    max_abs_delta = float(np.max(np.abs(res.Z_tr[:, idx_delta])))
    assert max_abs_delta > 0.5, f"Expected non-trivial binary DINA log-OR, got max_abs_delta={max_abs_delta}"

    # Verify every inner_sub_tr_means[mi][sk] is strictly on probability-difference scale [-1, 1]
    # and closely aligned with the assembled s_va mil__eff_cate / mil__t_diff means (no ~4x log-OR mismatch)
    assert len(res.inner_sub_tr_means) == 5
    for mi, sk_map in res.inner_sub_tr_means.items():
        z_itr_m, _ = res.inner_fold_bundles[mi]
        sf_m = res.inner_sub_splits[mi]
        assert set(sk_map.keys()) == {0, 1}
        for sk in (0, 1):
            m_eff = float(sk_map[sk]["eff"])
            m_td = float(sk_map[sk]["t_diff"])
            assert np.isfinite(m_eff) and -1.0 <= m_eff <= 1.0
            assert np.isfinite(m_td) and -1.0 <= m_td <= 1.0
            sva_mask = sf_m == sk
            sva_eff_mean = float(np.mean(z_itr_m[sva_mask, idx_cate]))
            sva_td_mean = float(np.mean(z_itr_m[sva_mask, idx_td]))
            # Same probability-difference scale: difference must be small (never ~4x log-OR inflation!)
            assert abs(m_eff - sva_eff_mean) < 0.35, (
                f"mi={mi} sk={sk}: tr_mean_eff={m_eff:.4f} vs sva_eff_cate_mean={sva_eff_mean:.4f}"
            )
            assert abs(m_td - sva_td_mean) < 0.35, (
                f"mi={mi} sk={sk}: tr_mean_td={m_td:.4f} vs sva_td_mean={sva_td_mean:.4f}"
            )

    # Also check exact analytical parity on a huge synthetic log-OR (+4.0)
    n_syn = 16
    sa_syn = {
        "le": np.zeros(n_syn),
        "ly0": np.full(n_syn, -1.5),
        "ly1": np.full(n_syn, 1.5),
        "br_max": np.zeros((n_syn, 3)),
        "br_att": np.zeros((n_syn, 3)),
        "b": np.zeros((n_syn, 16)),
    }
    z_syn, nm_syn = _assemble_mil_feature_matrix(sa_syn, np.full(n_syn, 4.0), "binary")
    c_syn = float(np.mean(z_syn[:, nm_syn.index("mil__eff_cate")]))
    d_syn = float(np.mean(z_syn[:, nm_syn.index("mil__eff_delta")]))
    assert d_syn == pytest.approx(4.0) and 0.5 < c_syn < 1.0


def test_mil_astra_4915faa0_f49_3_stage6_all_candidates_continuous_rmst_and_het() -> None:
    """Astra 4915faa0 §5.1 (F49-3): Exact 0.0 raw & centered s_va isolation across ALL Stage 6 midpoint
    candidates on V3.5's single active midpoint call per outer fold for continuous and RMST outcomes
    (zero loc_mj/sc_mj or nuisance leak).
    """
    import dataclasses
    import sys
    from unittest.mock import patch
    import oci.swarm_pipeline.unified_v3 as uv

    class _Stop(Exception):
        pass

    for out_type in ("continuous", "rmst"):
        st = _make_synthetic_note_study(150, 8, out_type, 29 if out_type == "continuous" else 31)
        tr = np.where(uv._swap_symmetric_folds(st.A_ctx, 3, seed=17) != 0)[0]
        in_f = uv._swap_symmetric_folds(st.A_ctx[tr], 3, seed=101)
        itr0 = np.where(in_f != 0)[0]
        sf_expect = in_f[itr0]
        idx = sf_expect == 1
        sva_global = tr[itr0[idx]]

        def _capture(alter: bool) -> dict[str, np.ndarray]:
            st_use = st
            if alter:
                if out_type == "continuous":
                    y_new = st.Y_ctx.copy()
                    y_new[sva_global] = y_new[sva_global] + 3.5
                    st_use = dataclasses.replace(st, Y_ctx=y_new)
                else:
                    t_new = st.event_time_ctx.copy()
                    e_new = st.event_indicator_ctx.copy()
                    t_new[sva_global] = np.clip(1.05 - t_new[sva_global], 0.05, 1.0)
                    e_new[sva_global] = np.where(t_new[sva_global] >= 1.0 - 1e-12, 0, 1 - e_new[sva_global]).astype(np.int8)
                    st_use = dataclasses.replace(st, Y_ctx=t_new, event_time_ctx=t_new, event_indicator_ctx=e_new)

            caps: dict[str, np.ndarray] = {}
            orig_smc = uv._solve_simplex_mse_core

            def _hook_smc(*a, **kw):
                d = sys._getframe(1).f_locals
                if "mj_oof" in d and int(d.get("mi", -1)) == 0:
                    assert np.array_equal(d["sf_m"], sf_expect)
                    for k, v in d["mj_oof"].items():
                        caps[k] = v[idx].copy()
                    raise _Stop
                return orig_smc(*a, **kw)

            def _first(jobs, **kw):
                uv._fit_outer_fold_universe(**jobs[0])

            est = UnifiedCausalPipelineV35(
                n_folds=3,
                n_fold_jobs=1,
                use_neural_text=False,
                use_neural_numeric=False,
                use_neural_mil=True,
                mil_encode_fn=_toy_chunk_encoder,
                mil_max_epochs_tier1=4,
                neural_device="cpu",
                mil_inner_folds=3,
                mil_integration_mode="superlearner",
            )
            with (
                patch.object(uv, "_solve_simplex_mse_core", _hook_smc),
                patch.object(uv, "_execute_outer_fold_universes", _first),
            ):
                try:
                    est.fit_predict(st_use, seed=0)
                except _Stop:
                    pass
            return caps

        p0, p1 = _capture(False), _capture(True)
        assert p0 and set(p0.keys()) == set(p1.keys())
        for req_k in ("b_arm_mid", "b_block", "b_sparse", "b_pair_spline", "b_lgb", "b_mil"):
            assert req_k in p0, f"Missing Stage 6 candidate {req_k} for {out_type}"
        for k in p0:
            raw_d = float(np.max(np.abs(p0[k] - p1[k])))
            cen_d = float(np.max(np.abs((p0[k] - p0[k].mean()) - (p1[k] - p1[k].mean()))))
            assert raw_d == 0.0 and cen_d == 0.0, f"Stage 6 F49-3 leak ({out_type}.{k}): raw={raw_d}, cen={cen_d}"






