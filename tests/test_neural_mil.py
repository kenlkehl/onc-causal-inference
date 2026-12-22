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
    est = UnifiedCausalPipelineV35(
        n_folds=3,
        n_fold_jobs=1,
        use_neural_text=True,
        use_neural_numeric=False,
        use_neural_mil=True,
        mil_mode="tier1_frozen",
        mil_inner_folds=3,
        mil_max_epochs_tier1=3,
        mil_encode_fn=_toy_chunk_encoder,
        neural_device="cpu",
    )
    pred = est.fit_predict(st, seed=0)
    pred.validate(16, outcome_type, horizon=1.0 if outcome_type == "rmst" else None)
    exp_cols = 30 if outcome_type == "binary" else 29
    assert pred.extra["neural_mil_active"] is True
    assert pred.extra["neural_mil_mode"] == "tier1_frozen"
    assert pred.extra["neural_mil_n_features"] == exp_cols
    assert pred.extra["neural_text_active"] is False  # Cleanly replaced by MIL!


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


